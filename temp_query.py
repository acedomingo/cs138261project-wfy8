import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
from hargreaves import compute_et0_cm

# Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# Make sure all required weather variables are listed here
# The order of variables in hourly or daily is important to assign them correctly below
years = [i for i in range(2016, 2027)]
weather_by_year = {}
url = "https://archive-api.open-meteo.com/v1/archive"

for yr in years:
    params = {
        "latitude": 15.7161,
        "longitude": 120.9031,
        "start_date": f"{yr}-01-01",
        "end_date": f"{yr}-04-30",
        "daily": [
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
        ],
        "timezone": "Asia/Manila",
    }
    response = openmeteo.weather_api(url, params=params)[0]
    daily = response.Daily()

    dates = pd.date_range(
        start=pd.to_datetime(daily.Time(), unit="s", utc=True).tz_convert("Asia/Manila"),
        end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True).tz_convert("Asia/Manila"),
        freq=pd.Timedelta(seconds=daily.Interval()),
        inclusive="left",
    )

    t_mean = daily.Variables(0).ValuesAsNumpy()
    t_max = daily.Variables(1).ValuesAsNumpy()
    t_min = daily.Variables(2).ValuesAsNumpy()
    precip_mm = daily.Variables(3).ValuesAsNumpy()

    df = pd.DataFrame({
        "date": dates,
        "t_mean": t_mean,
        "t_max": t_max,
        "t_min": t_min,
        "precip_cm": precip_mm / 10.0,  # Convert mm/day to cm/day
        "et0_cm": compute_et0_cm(dates, t_mean, t_max, t_min),
    })
    weather_by_year[yr] = df
    df.to_csv(f"nueva_ecija_{yr}.csv", index=False)
