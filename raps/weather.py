import requests
import urllib3
import math
from datetime import datetime

# Disable SSL warnings when verify=False is used (temporary debugging purpose)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def wet_bulb_stull(temp_c, rh_percent):
    """
    Wet-bulb temperature [degC] from air temperature [degC] and relative humidity [%], using Stull (2011),
    J. Appl. Meteor. Climatol. 50, 2267. Fit for RH 5-99 % and T -20 to 50 degC at sea-level pressure
    (error about 0.3 K); outside that range the value is clipped to the air temperature at most.
    """
    rh = min(max(rh_percent, 1.0), 100.0)
    tw = (temp_c * math.atan(0.151977 * math.sqrt(rh + 8.313659))
          + math.atan(temp_c + rh) - math.atan(rh - 1.676331)
          + 0.00391838 * rh ** 1.5 * math.atan(0.023101 * rh) - 4.686035)
    return min(tw, temp_c)


class Weather:
    def __init__(self, start: datetime | None, config):
        """
        Initialize the Weather class with configuration loaded from a JSON file.
        If zip_code and country_code are provided, the coordinates (lat, lon)
        will be retrieved once and stored.
        """
        self.config = config
        self.zip_code = config['ZIP_CODE']
        self.country_code = config['COUNTRY_CODE']
        self.lat = None
        self.lon = None
        self.weather_cache = {}  # Cache for storing weather data for the entire day
        self.has_coords = False
        self.start = start

        # Retrieve coordinates if zip_code and country_code are provided
        if self.zip_code and self.country_code:
            self.lat, self.lon = self.get_coordinates()
            if self.lat is None or self.lon is None:
                print("Warning: Unable to retrieve coordinates. Please check the zip code and country code.")
            else:
                self.has_coords = True
                # Specify the date you want to fetch weather data for

                if self.start is not None:
                    target_date = self.start.strftime('%Y-%m-%d')
                    self.retrieve_weather_data_for_day(target_date)  # Pre-fetch weather data for the current day
        else:
            print("Warning: zip_code and country_code are not specified. Coordinates will be None.")

    def get_coordinates(self):
        """
        Retrieve coordinates for a given ZIP code using Nominatim.
        Returns:
        tuple: (lat, lon) if found, otherwise (None, None).
        """
        if not self.zip_code or not self.country_code:
            print("Error: ZIP code or country code is not specified.")
            return None, None

        geocoding_url = "https://nominatim.openstreetmap.org/search?" + \
                        f"postalcode={self.zip_code}&country={self.country_code}&format=json"
        headers = {
            'User-Agent': 'ExaDigiT'  # Custom User-Agent header
        }
        response = requests.get(geocoding_url, headers=headers, verify=False)  # Disable SSL verification temporarily

        # Check for successful response
        if response.status_code == 200:
            try:
                data = response.json()  # Attempt to parse the JSON response
                if len(data) > 0:
                    return float(data[0]['lat']), float(data[0]['lon'])
                else:
                    print("No data found for the provided ZIP code.")
                    return None, None
            except requests.exceptions.JSONDecodeError:
                print("Error: Response is not in JSON format.")
                return None, None
        else:
            print(f"Error fetching coordinates. Status Code: {response.status_code}")
            return None, None

    def retrieve_weather_data_for_day(self, date):
        """
        Retrieve all weather data for a specific date and cache it.
        """
        if self.lat is None or self.lon is None:
            print("Error: Latitude and longitude are not set. Please provide valid ZIP code and country code.")
            return

        weather_url = "https://archive-api.open-meteo.com/v1/archive?" + \
                      f"latitude={self.lat}&longitude={self.lon}&" + \
                      f"start_date={date}&end_date={date}&temperature_unit=celsius&" + \
                      "hourly=temperature_2m,relative_humidity_2m"
        response = requests.get(weather_url, verify=False)  # Disable SSL verification temporarily

        # Check for successful response
        if response.status_code == 200:
            try:
                data = response.json()  # Attempt to parse the JSON response
                if 'hourly' in data and 'temperature_2m' in data['hourly']:
                    times = data['hourly']['time']
                    temperatures = data['hourly']['temperature_2m']
                    humidities = data['hourly'].get('relative_humidity_2m') or [None] * len(times)

                    # Cache the wet-bulb temperature (what the cooling tower sees) for fast lookup
                    for i, time in enumerate(times):
                        temp_celsius, rh = temperatures[i], humidities[i]
                        if temp_celsius is None or rh is None:
                            print(f"Warning: Missing temperature/humidity data for {time}. Skipping entry.")
                            continue
                        self.weather_cache[time] = wet_bulb_stull(temp_celsius, rh) + 273.15  # Kelvin
                else:
                    print("Error fetching weather data.")
            except requests.exceptions.JSONDecodeError:
                print("Error: Response is not in JSON format.")
        else:
            print(f"Error fetching weather data. Status Code: {response.status_code}")

    def get_temperature(self, target_datetime):
        """
        Get the wet-bulb temperature [K] for a specific datetime from cached data (None if unavailable).
        """
        if not self.has_coords:
            print("Error: Latitude and longitude are not set. Please provide valid ZIP code and country code.")
            return None

        # Round target_datetime to the nearest previous hour
        target_hour = target_datetime.replace(minute=0, second=0, microsecond=0)

        # Convert to string format without timezone info to match cache format
        target_hour_str = target_hour.isoformat(timespec='minutes').replace('+00:00', '')  # Remove timezone information

        # Retrieve from cache
        if target_hour_str in self.weather_cache:
            return self.weather_cache[target_hour_str]
        else:
            # If not cached, retrieve weather data for the day and retry
            self.retrieve_weather_data_for_day(target_datetime.date())
            return self.weather_cache.get(target_hour_str, None)
