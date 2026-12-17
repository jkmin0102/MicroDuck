"""XIAO RP2040 and two FEETECH FS0307 shoulder servos."""

from math import cos, pi
from machine import Pin, PWM
from time import sleep_ms, ticks_diff, ticks_ms
from waveform import LEAD_IN_MS, PWM_HZ, WAVE_MS, wave_offset_us


SERVO_PINS = (26, 27)  # XIAO D0, D1
WAVE_PIN, PARK_PIN = 28, 29  # XIAO D2, D3; momentary buttons to GND
CENTER_US = (1500, 1500)
DIRECTION = (1, -1)  # Mirrored horn installation. Verify both lift together.
AMPLITUDE_US = 50  # First clearance check. Raise to 150 for nominal +/-15 deg.
PARK_MS = 600
DEBOUNCE_MS = 35


class Button:
    def __init__(self, gpio, now):
        self.pin = Pin(gpio, Pin.IN, Pin.PULL_UP)
        self.sample = self.accepted = self.pin.value()
        self.changed_at = now

    def pressed(self, now):
        value = self.pin.value()
        if value != self.sample:
            self.sample, self.changed_at = value, now
        if value == self.accepted or ticks_diff(now, self.changed_at) < DEBOUNCE_MS:
            return False
        self.accepted = value
        return value == 0


class ArmDemo:
    def __init__(self):
        self.outputs = []
        self.mode = "disarmed"
        self.offset_us = 0.
        self.park_from_us = 0.
        self.started = 0
        self.disable()

    def drive(self, offset_us):
        self.offset_us = max(-AMPLITUDE_US, min(AMPLITUDE_US, offset_us))
        for pwm, center, direction in zip(self.outputs, CENTER_US, DIRECTION):
            pulse_us = round(center + direction * self.offset_us)
            pwm.duty_ns(pulse_us * 1000)

    def disable(self):
        for output in self.outputs:
            output.deinit()
        self.outputs.clear()
        for gpio in SERVO_PINS:
            Pin(gpio, Pin.OUT, value=0)
        self.mode = "disarmed"

    def update(self, now, wave_pressed, park_pressed):
        if park_pressed:
            if self.mode == "disarmed":
                for gpio, center in zip(SERVO_PINS, CENTER_US):
                    self.outputs.append(PWM(Pin(gpio), freq=PWM_HZ, duty_ns=center * 1000))
                self.mode = "parked"
            elif self.mode == "waving":
                self.park_from_us = self.offset_us
                self.started, self.mode = now, "parking"
        elif wave_pressed and self.mode == "parked":
            self.started, self.mode = now, "waving"

        elapsed = ticks_diff(now, self.started)
        if self.mode == "waving":
            phase_ms = elapsed - LEAD_IN_MS
            self.drive(wave_offset_us(phase_ms, AMPLITUDE_US))
            if phase_ms >= WAVE_MS:
                self.mode = "parked"
        elif self.mode == "parking":
            fraction = min(elapsed / PARK_MS, 1.)
            self.drive(self.park_from_us * .5 * (1. + cos(pi * fraction)))
            if fraction >= 1.:
                self.mode = "parked"


def main():
    demo = ArmDemo()
    try:
        if not 0 < AMPLITUDE_US <= 150 or any(not 1400 <= center <= 1600 for center in CENTER_US):
            raise ValueError("Calibration must stay inside the first-trial pulse limits")
        now = ticks_ms()
        wave_button = Button(WAVE_PIN, now)
        park_button = Button(PARK_PIN, now)
        while True:
            now = ticks_ms()
            demo.update(now, wave_button.pressed(now), park_button.pressed(now))
            sleep_ms(10)
    finally:
        demo.disable()


if __name__ == "__main__":
    main()
