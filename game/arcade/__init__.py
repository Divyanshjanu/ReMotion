"""
ReMotion arcade - one action game per exercise.

make_game(exercise) returns the game for that exercise, or None when the exercise has
no arcade game yet (the game loop then shows the classic Climb game).
"""

def _games():
    from game.arcade.laser import LaserDodge
    return {"squat": LaserDodge}


def make_game(info, size=(640, 540)):
    try:
        cls = _games().get(info.key)
    except ImportError as err:            # e.g. Pillow missing: fall back to Climb
        print(f"Arcade games unavailable ({err}); using the Climb game.")
        return None
    return cls(info, size) if cls else None
