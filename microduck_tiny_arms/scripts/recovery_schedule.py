"""Exact update-based saving/evaluation without interrupting the PPO loop."""


def scheduled_runner(base, *, start_update, updates, save_every, eval_every, evaluate,
                     after_save=None):
    """Base runner calls save each iteration; filter before expensive exports.

    The callback runs synchronously after saving. Training buffers, optimizer,
    RNG state, and normalizers stay in the parent process while evaluation is
    performed in a separate process. Iteration 999 is completed update 1000.
    """
    final_update = start_update + updates

    class ScheduledRunner(base):
        def save(self, path, infos=None):
            completed = int(self.current_learning_iteration) + 1
            do_eval = bool(eval_every and (completed % eval_every == 0 or completed == final_update))
            do_save = (completed % save_every == 0 or completed == final_update or do_eval)
            if not do_save or getattr(self, "_last_scheduled_save", None) == completed:
                return
            super().save(path, infos)
            self._last_scheduled_save = completed
            if after_save is not None:
                after_save(path, completed)
            if do_eval:
                evaluate(path, completed)

    return ScheduledRunner
