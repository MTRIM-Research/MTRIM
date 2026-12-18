from mtrim_boxes import DualViews, parse
from clear_front import revise


class DualViews22(DualViews):

    def prepare(self, front_rgb, wrist_rgb, dialogue, rewritten):
        pair = parse(dialogue, rewritten)
        if pair is None or set(pair) != {20, 21}:
            return super().prepare(front_rgb, wrist_rgb, dialogue, rewritten)
        front = revise(front_rgb, self.segment("front", front_rgb), pair, "both")
        wrist = self.adapters["wrist"].present(wrist_rgb, dialogue, rewritten)
        return tuple((dict(front=x, wrist=y) for (x, y) in zip(front, wrist)))
