"""Connect agents to the rules engine using only player-specific views."""

from agents import BaselineAgent
from game import Game
from players import PLAYERS
from credibility import CredibilityStore


def next_actor(game, agents, last_speaker=None):
    """Shared scheduler for fresh games and controlled checkpoint continuations."""
    actors = game.actors()
    if not actors:
        raise RuntimeError(f"No actor can act during phase {game.phase}.")
    if game.phase == 'discussion':
        priorities = {s: agents[s].discussion_priority(game.project(s)) for s in actors}
        start = 0 if last_speaker is None else (last_speaker+1) % game.n
        seat = max(actors, key=lambda s: (priorities[s], -((s-start) % game.n)))
        return seat, seat
    return actors[0], last_speaker


def run_game(seed: int, max_actions: int = 2000, research_log=None, memo_assumptions=None, trace_log=None) -> dict:
    # create one game and one separate baseline agent for each person in the roster
    game = Game(players=len(PLAYERS), seed=seed)
    # all players use the same strategy, but each gets their own random number generator
    # including the seat in the seed keeps their random choices from sharing one sequence
    credibility = CredibilityStore(len(PLAYERS))
    agents = [BaselineAgent(seed * len(PLAYERS) + seat, credibility.row(seat),
                            (memo_assumptions or {}).get(seat, (memo_assumptions or {}).get(str(seat))),
                            trace_decisions=trace_log is not None)
              for seat in range(len(PLAYERS))]
    # save the parameters used by this run, not whatever globals might be edited afterward
    from replay import capture_settings, save_research
    settings = capture_settings()
    recorder = None

    def finish():
        if research_log is not None:
            save_research(research_log, game, credibility, settings, memo_assumptions or {})
        if recorder is not None:
            recorder.save(trace_log)
        return game.project()
    for seat, agent in enumerate(agents):
        agent.observe(game.project(seat))
    if trace_log is not None:
        from decision_trace import DecisionRecorder
        recorder = DecisionRecorder(game, agents, settings, memo_assumptions or {})
    last_speaker = None

    # one loop is one action, not one round; a round needs several actions and votes
    # the limit stops a game from running forever if something prevents it from finishing
    for _ in range(max_actions):
        if game.winner:
            # no seat is supplied, so return the public spectator view of the finished game
            return finish()
        seat, last_speaker = next_actor(game, agents, last_speaker)
        # give this agent only their own view, then carry out their chosen legal action
        view = game.project(seat)
        offset = len(game.events)
        action = agents[seat].choose(view)
        game.apply(seat, action)
        # observe at event time, even when it isn't this player's turn. hidden ballots
        # stay hidden until all votes are in, so sequential submission gives no advantage
        for observer, agent in enumerate(agents):
            agent.observe(game.project(observer))
        if recorder is not None:
            recorder.after_action(game, agents, seat, action, offset, view)

    # the final allowed action might have won the game, so check before reporting a timeout
    if game.winner:
        return finish()
    # reaching the action limit is an error, not a draw or a win for either team
    raise RuntimeError(f"Seed {seed} did not finish within {max_actions} actions.")
