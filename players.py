"""Player identities; Game shuffles these names into seats using its seed."""

# this tuple is the canonical roster, not the seating order of a new game
# these are labels, not separate personality models; every seat uses a BaselineAgent
# secret roles are assigned by Game, so a name does not imply liberal, fascist, or Hitler
# old version-1 replay files use this original fixed seating order
PLAYERS = (
    "Daniel Allen",
    "Ryan Espinoza",
    "Jerry Liu",
    "Keegan Brady",
    "Kristof Spellen",
    "Hanem Koregama",
)
