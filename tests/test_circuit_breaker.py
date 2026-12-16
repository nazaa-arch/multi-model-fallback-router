import unittest

from fallback_router.circuit_breaker import CircuitBreaker, CircuitState
from fallback_router.config import CircuitBreakerConfig


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestCircuitBreaker(unittest.TestCase):
    def test_trips_on_threshold_and_recovers_via_half_open(self) -> None:
        clock = FakeClock()
        cb = CircuitBreaker(
            provider_name="claude-primary",
            config=CircuitBreakerConfig(
                failure_threshold=2, cooldown_seconds=10.0, half_open_max_calls=1
            ),
            clock=clock,
        )

        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertTrue(cb.allow_request())

        cb.record_failure()
        self.assertEqual(cb.state, CircuitState.CLOSED)

        cb.record_failure()
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertFalse(cb.allow_request())
        self.assertEqual(cb.snapshot().total_trips, 1)

        # Advance past cooldown -> HALF_OPEN allows 1 probe call
        clock.advance(10.0)
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)
        self.assertTrue(cb.allow_request())
        self.assertFalse(cb.allow_request())

        # Probe fails -> back to OPEN
        cb.record_failure()
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertEqual(cb.snapshot().total_trips, 2)

        # Advance past cooldown -> probe succeeds -> CLOSED
        clock.advance(10.5)
        self.assertTrue(cb.allow_request())
        cb.record_success()
        self.assertEqual(cb.state, CircuitState.CLOSED)
        self.assertEqual(cb.snapshot().consecutive_failures, 0)

    def test_retry_after_opens_circuit_immediately_for_extended_cooldown(self) -> None:
        clock = FakeClock()
        cb = CircuitBreaker(
            provider_name="claude-primary",
            config=CircuitBreakerConfig(failure_threshold=5, cooldown_seconds=10.0),
            clock=clock,
        )
        cb.record_failure(retry_after_seconds=25.0)
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertAlmostEqual(cb.snapshot().open_until_remaining_s, 25.0)

        clock.advance(20.0)
        self.assertEqual(cb.state, CircuitState.OPEN)

        clock.advance(5.0)
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)


if __name__ == "__main__":
    unittest.main()
