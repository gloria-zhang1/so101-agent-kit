"""The null policy: it never moves and idles until the budget runs out. It should score 0."""


def run(env):
    while True:
        env.station.tick(1.)
