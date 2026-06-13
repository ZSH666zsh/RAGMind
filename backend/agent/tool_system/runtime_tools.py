from datetime import datetime
from zoneinfo import ZoneInfo


def current_datetime(timezone: str = "Asia/Shanghai") -> dict:
    now = datetime.now(ZoneInfo(timezone))
    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": ["一", "二", "三", "四", "五", "六", "日"][now.weekday()],
        "timezone": timezone,
    }