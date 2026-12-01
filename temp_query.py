import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

# Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

url = "https://archive-api.open-meteo.com/v1/archive"
years = range(2016, 2027)
weather_by_year = {}

for yr in years:
    params = {
        "latitude": 15.7161,
        "longitude": 120.9031,
        "start_date": f"{yr}-01-01",
        "end_date": f"{yr}-04-30",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "temperature_2m_mean",
            "et0_fao_evapotranspiration",
        ],
        "timezone": "Asia/Singapore",
    }
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]

    daily = response.Daily()
    daily_temperature_2m_max = daily.Variables(0).ValuesAsNumpy()
    daily_temperature_2m_min = daily.Variables(1).ValuesAsNumpy()
    daily_precipitation_sum = daily.Variables(2).ValuesAsNumpy()
    daily_temperature_2m_mean = daily.Variables(3).ValuesAsNumpy()
    daily_et0_fao_evapotranspiration = daily.Variables(4).ValuesAsNumpy()

    dates = pd.date_range(
        start=pd.to_datetime(daily.Time(), unit="s", utc=True),
        end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=daily.Interval()),
        inclusive="left",
    ).tz_convert(response.Timezone().decode())

    df = pd.DataFrame({
        "date": dates,
        "t_max": daily_temperature_2m_max,
        "t_min": daily_temperature_2m_min,
        "t_mean": daily_temperature_2m_mean,
        "precip_cm": daily_precipitation_sum / 10.0,            # mm/day -> cm/day
        "et0_cm": daily_et0_fao_evapotranspiration / 10.0,      # mm/day -> cm/day
    })

    weather_by_year[yr] = df
    df.to_csv(f"nueva_ecija_{yr}.csv", index=False)

print("Saved updated 2016-2026 CSVs with FAO-56 ET0.")