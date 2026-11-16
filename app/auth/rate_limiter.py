import time
from threading import Lock
from typing import Dict, List, Optional, Tuple


class LoginRateLimiter:
    """
    Thread-safe, in-memory rate limiter protecting against brute-force login attempts.
    Tracks failed attempts by client key (IP address or IP:email).
    """

    def __init__(self, max_attempts: int = 5, window_seconds: int = 300):
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._lock = Lock()
        self._failures: Dict[str, List[float]] = {}

    def is_blocked(self, key: str) -> Tuple[bool, int]:
        """
        Checks if a client key is currently blocked.
        Returns:
            (is_blocked: bool, retry_after_seconds: int)
        """
        now = time.time()
        with self._lock:
            timestamps = self._failures.get(key, [])
            valid_timestamps = [t for t in timestamps if now - t < self.window_seconds]

            if len(valid_timestamps) != len(timestamps):
                if valid_timestamps:
                    self._failures[key] = valid_timestamps
                else:
                    self._failures.pop(key, None)

            if len(valid_timestamps) >= self.max_attempts:
                oldest_relevant = valid_timestamps[0]
                retry_after = max(1, int(self.window_seconds - (now - oldest_relevant)))
                return True, retry_after
            return False, 0

    def record_failure(self, key: str) -> Tuple[bool, int]:
        """
        Records a failed login attempt for a key.
        Returns:
            (is_blocked: bool, retry_after_seconds: int)
        """
        now = time.time()
        with self._lock:
            timestamps = self._failures.get(key, [])
            valid_timestamps = [t for t in timestamps if now - t < self.window_seconds]
            valid_timestamps.append(now)
            self._failures[key] = valid_timestamps

            if len(valid_timestamps) >= self.max_attempts:
                oldest_relevant = valid_timestamps[0]
                retry_after = max(1, int(self.window_seconds - (now - oldest_relevant)))
                return True, retry_after
            return False, 0

    def record_success(self, key: str) -> None:
        """
        Clears recorded failures upon successful authentication.
        """
        with self._lock:
            self._failures.pop(key, None)

    def reset(self) -> None:
        """
        Resets all recorded rate limiter state (used in testing).
        """
        with self._lock:
            self._failures.clear()


# Global default instance
_login_rate_limiter = LoginRateLimiter(max_attempts=5, window_seconds=300)


def get_login_rate_limiter() -> LoginRateLimiter:
    return _login_rate_limiter
