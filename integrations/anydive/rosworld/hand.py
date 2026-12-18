from time import monotonic


class Interrupted(Exception):
    pass


class HandMotion:
    _motion = None

    def advance(self, seconds, stop_condition=None):
        from greenlet import getcurrent
        if getcurrent() is not self._motion:
            return super().advance(seconds, stop_condition)
        for _ in range(round(seconds * self.physics_hz)):
            if monotonic() >= self._deadline:
                self._motion.parent.switch()
            if not self._current():
                raise Interrupted
            super().advance(self.physics_dt, stop_condition)

    def execute_hand(self, action, slice_s, current):
        from greenlet import greenlet
        if not isinstance(action, dict) or action.get('skill') != 'robot_step':
            raise ValueError('Expected a single native ROSWorld robot_step')
        self._motion = greenlet(self.robot_step)
        self._current = current
        try:
            self._deadline = monotonic() + slice_s
            self._motion.switch(action)
            while not self._motion.dead:
                yield
                self._deadline = monotonic() + slice_s
                self._motion.switch()
            return 'executed'
        except Interrupted:
            for side, control in self.controls.items():
                control.freeze_arm()
                control.hand_target = self.robots[side].get_joint_positions()[0, control.hand_ids].copy()
            return 'stopped'
        finally:
            self._motion = self._current = None
            self.flush_input()
