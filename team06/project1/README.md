# Description

This README has been modified to explain our process and decision making within
the 5 different varriants. We went variant by variant building on our code, and
ended up with a pacifist version of bomberman... where the bomb mechanic was
not even used throughout all 5 variants. We implemented A* for all of our 
navigation, and expectimax/minimax when it comes to running from the monsters

# Your goal #

In this scenario, you must plan the route of your agent from the top-left
corner to the exit.

## Variant 1: Alone in the world ##

In the first variant of this scenario, the world is deterministic and your agent
is alone in the environment.

# How we did it 

We set up A* to navigate a path to the end door. Our character starts at (0,0) with no
monsters and finds it's way to the door. The functions are as follows:

heuristic - uses manhattan distance to calculate how many moves remain between two cells

get_neighbors - finds adjacent cells that are inside the map and not in walls

astar_search - uses priority queue to explore cells and find the end. uses the 
cost so far and the heuristic to estimate the exit. 

find_exit - returns exit coordinates

## Variant 2: Stupid monster ##

In the second variant of this scenario, a stupid monster is present. The monster
chooses its next cell uniformly at random among the possible reachable cells.

# How we did it

We instated our state machine starting in Variant 2. We made it so that the states
are navigate and run away. Navigate uses A*, run away uses expectimax.

New functions:

get_legal_moves - finds the available and legal moves in four directions

run_away_state - scores the outcomes. reaching the exit gives a good score, while being near 
the monster gives a low score. 

max_value - examine possible moves and returns best score

expected_value - averages scores of monster moves considered by the search

expectimax - instates expectimax algorithm

## Variant 3: Self-preserving monster ##

In the third variant of this scenario, a smarter monster is present:
- The monster goes straight until it has reached an obstacle
- When it reaches an obstacle, it changes direction at random among the cells
  that are walkable and are not an explosion (if an agent, monster or character,
  touches an explosion, it dies)
- If the 8-distance of your agent to the monster is 1, the monster attacks your
  agent immediately and kills it

# How we did it

Variant 3 we imporved the state machine. We added minimax with alpha beta pruning 
so that it is equipped for both a smart or stupid monster, depending on the scenario

__init__() now stores a monster type, so that the state machine can select a response

monster_distance - adds 8 directions (N,S,E,W and diagonals)

find monster - returns both the monster and it's position

get_legal_moves - includes diagonals

get_monster_moves - lists modeled monster moves in 8 directions

eval_board - scores positions for minimax. Rewards getting to exit, penalizes positions near
monsters

expected_value - uses get_monster_moves when modeling possible moves in retained expectimax
branch

minimax_max/minimax_min - evaluates best possible responses and monster worst responses. Uses
Alpha/Beta pruning to cut branches

do - Now uses minimax for the smart monster

## Variant 4: Aggressive monster ##

In the fourth variant of this scenario, an aggressive monster is present:
- The monster goes straight until it has reached an obstacle
- When it reaches an obstacle, it changes direction at random among the cells
  that are walkable and are not an explosion (if an agent, monster or character,
  touches an explosion, it dies)
- If the 8-distance of your agent to the monster is 2, the monster moves towards
  your agent and attempts to kill it

# How we did it

Variant 4 introduces the aggressive monster. The detection range posed a problem, but
we ended up using minimax still to evade the aggressive monster. Our main challenge
was being backed into a corner. While we could've implemented the bomb mechanic,
we still managed to make the pacifist run possible.

__init__() now takes monster_direction, danger radius increased to 4 so that 
evasion can begin sooner

minimax_min - now  models an aggressive move when within 8 distance 2. Otherwise,
monster is modeled to continue its current direction when possible

minimax - now avoids the monster's exact predicted cell when no move is ideal for 
safety distance. When moves have equal scores, it peicks the one with more moves

do - now stores the monster's sensed movements, uses it to estimate the next pose 
before selecting the next minimax move.

## Variant 5: Stupid and Aggressive monsters together ##

In the fifth variant of this scenario, two monsters are present: an aggressive
one and a stupid one.

# How we did it

Variant 5 was unique by adding an additional monster. Now, we had to pick and choose
our battles. With a higher monster detection range, our character got stuck more. With a lesser,
we had much more success. Now, our code is able to track two monsters and determine states by 
focusing on one at a time. 

find_monster() - now returns a list of all monsters and their positions

check_move_multiple_monsters - estimates each monters next position using it's selected direction
and checks the proposed destination against both. If the move is far from both monsters, we keep 
the move. if not, it chooses a safe move closer to the exit

do - now selects the nearest monster to decide which strategy to run. expectimax for the stupid,
minimax for aggressive. A* when the nearest monster is outside the danger radius.