"""Desktop app: Pomodoro cycle (25 min work / 5 min break) and away notifications.

Owner: Jenusan. Detection is paused during breaks; an alert fires after the
smoothed state has been "away" for the configured threshold (default 60 s).
"""
