# This is necessary to find the main code
import sys
sys.path.insert(0, '../../Bomberman')
sys.path.insert(1, '..')

# Import necessary stuff
import random
from game import Game
from entity import CharacterEntity
from monsters.stupid_monster import StupidMonster
from monsters.selfpreserving_monster import SelfPreservingMonster

# TODO This is your code!

class QCharacter(CharacterEntity):
    """Approximate Q-learning function"""

    def __init__(self, name, avatar, x, y, danger_radius=5):
        super().__init__(name, avatar, x, y)

        self.alpha = 0.05 # learning rate, changed from .2
        self.gamma = 0.9  # Discount factor

        # Q(s, a) weights
        self.weights = {
            "down": 1.0,
            "monster_distance": 5.0,
            "danger": -12.0,
            "exit_progress": 2.0,
            "escape_options": 5.0
        }

        # each monster gets its own copy of the weights
        # so learning near one monster does not change how we act near the other
        self.weight_sets = {
            "stupid": dict(self.weights),
            "aggressive": dict(self.weights)
        }

        # Used for bombing walls
        self.state = "move_down"
        self.timer = 0

        # remember what row we put the bomb on
        self.bomb_y = 0

        # smart monster so we give it a little more space
        self.danger_radius = danger_radius

        # Adding memory - Next observed world state is used to
        # calculate it's reward and perform Q-learning updates

        self.previous_features = None
        self.previous_weights = None
        self.previous_goal_distance = None
        self.previous_margin = None

    def distance(self, p1, p2):
        """Manhattan distance"""
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def monster_distance(self, p1, p2):
        """Distance to monster including diagonals"""
        return max(
            abs(p1[0] - p2[0]),
            abs(p1[1] - p2[1])
        )

    def find_exit(self, wrld):
        """Find the exit"""

        for x in range(wrld.width()):
            for y in range(wrld.height()):

                if wrld.exit_at(x, y):
                    return (x, y)

        return None

    def find_both_monsters(self, wrld):
        """Find the monster"""

        found = []

        for x in range(wrld.width()):
            for y in range(wrld.height()):
                monsters = wrld.monsters_at(x, y)

                if monsters:
                    for monster in monsters:
                        found.append((monster, (x,y)))
        
        return found

    def find_monster(self, wrld):
        """Return the monster that is closest, or it's predicted position"""

        closest_monster = None
        closest_position = None
        closest_distance = float("inf")

        for monster, position in self.find_both_monsters(wrld):
            predicted = self.predict_monster(monster, position, wrld)

            distance = min( self.monster_distance((self.x, self.y), position), self.monster_distance((self.x, self.y), predicted))

            if distance < closest_distance:
                closest_distance = distance
                closest_monster = monster
                closest_position = position

        return closest_monster, closest_position
                

    def predict_monster(self, monster, monster_pos, wrld):
        """Predict the next position from the monster's current dx and dy"""

        if monster is None or monster_pos is None:
            return monster_pos

        # getattr is 0 if there is no dx or dy
        nx = monster_pos[0] + getattr(monster, "dx", 0)
        ny = monster_pos[1] + getattr(monster, "dy", 0)

        nx = max(0, min(wrld.width() - 1, nx))
        ny = max (0, min(wrld.height() - 1, ny))

        if wrld.wall_at(nx, ny):
            return monster_pos

        return (nx, ny)

    def get_legal_moves(self, wrld, x, y):
        """Find moves we are allowed to make, with a lookahead"""

        # monster cells and predicted monster cells are occupied
        monsters = []

        for monster, position in self.find_both_monsters(wrld):
            monsters.append(position)
            monsters.append(self.predict_monster(monster, position, wrld))

        # eight direction moves
        moves = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (0,0)]

        legal_moves = []
        escape_moves = [] # emergency fallback
        best_escape = -float("inf")

        for dx, dy in moves:

            nx = x + dx
            ny = y + dy
            next_pos = (nx, ny)

            #reject moves that are non valid

            if not (0 <= nx < wrld.width() and 0 <= ny < wrld.height()):
                continue
            
            if  (wrld.wall_at(nx, ny) or wrld.explosion_at(nx, ny) or wrld.monsters_at(nx, ny)):
                continue

            if next_pos in monsters:
                continue

            if wrld.bomb_at(nx, ny) and next_pos != (x,y):
                continue

            # dont walk into the explosion

            danger = False

            for bomb in wrld.bombs.values():
                if self.blast(wrld, nx, ny, bomb):
                    if (bomb.timer <= 1 or not self.blast(wrld, x, y, bomb)):
                        danger = True
                        break

            if danger:
                continue

            # margin measures distance remaining beyond each monster's attack clearance

            escape_distance = float("inf")
            too_close = False

            for monster, position in self.find_both_monsters(wrld):
                if monster.name == "aggressive":
                    clearance = 2
                else:
                    clearance = 1

                predicted = self.predict_monster(monster, position, wrld)
                current_distance = self.monster_distance(next_pos, position)
                predicted_distance = self.monster_distance(next_pos, predicted)
                margin = min(current_distance, predicted_distance) - clearance
                escape_distance = min(escape_distance, margin)

                if (current_distance <= clearance or predicted_distance <= clearance):
                    too_close = True

            if not too_close:
                legal_moves.append((dx, dy))

            if escape_distance > best_escape:
                best_escape = escape_distance
                escape_moves = [(dx, dy)]

            elif escape_distance == best_escape:
                escape_moves.append((dx, dy))

        # perfer legal movies, only use emergency moves when compromised
        if legal_moves:
            return self.get_future_moves(wrld, legal_moves)

        return self.get_future_moves(wrld, escape_moves)

    def future_monster_moves(self, wrld, monster, character_pos):
        """Where could the monster be next turn"""


        x, y = monster.x, monster.y
        steps = []

    # aggressive attacks when it detects us, otherwise it continues in 
    # its current direction
        if monster.name == "aggressive":
            nx = x + monster.dx
            ny = y + monster.dy

            change_direction = not (0 <= nx < wrld.width() and 0 <= ny < wrld.height())

            if not change_direction:
                change_direction = (wrld.wall_at(nx, ny) or wrld.explosion_at(nx, ny) 
                or wrld.monsters_at(nx, ny) or wrld.exit_at(nx, ny))

            if (self.monster_distance((x,y), character_pos) <= 2 and not change_direction):
                return [character_pos]

            if (not change_direction and (monster.dx != 0 or monster.dy != 0)):
                return [(nx, ny)]

        # when the path is not fixed, list destinations that can be chosed
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                nx = x + dx
                ny = y + dy

                if not (0 <= nx < wrld.width() and 0 <= ny < wrld.height()):
                    continue

                if monster.name == "aggressive":
                    walkable = (wrld.exit_at(nx, ny) or wrld.empty_at(nx, ny))
                else:
                    walkable = not wrld.wall_at(nx, ny)

                if walkable:
                    steps.append((nx, ny))

        if not steps:
            steps.append((x,y))

        return steps

    def future_monster_score(self, wrld, move):
        """how often a candidate move leaves a safe next response"""

        # temporarily give the sensed character the command, uses the
        # maybe_place_bomb flag to record the request made byb place_bomb
        # next() advances the copy and returns it's events

        character = wrld.me(self)

        old_move = (character.dx, character.dy)
        old_bomb = character.maybe_place_bomb

        character.move(move[0], move[1])
        character.maybe_place_bomb = self.maybe_place_bomb

        future, events = wrld.next()

        # restore the sensed character

        character.move(old_move[0], old_move[1])
        character.maybe_place_bomb = old_bomb

        found_exit = False

        # each event has a tpe, death = 0 and exit = 1

        for event in events:
            if event.tpe == event.CHARACTER_KILLED_BY_MONSTER:
                if event.character.name == self.name:
                    return 0.0

            elif event.tpe == event.BOMB_HIT_CHARACTER:
                if event.other.name == self.name:
                    return 0.0

            elif event.tpe == event.CHARACTER_FOUND_EXIT:
                if event.character.name == self.name:
                    found_exit = True

        if found_exit:
            return 1.0

        player = future.me(self)

        if player is None:
            return 0.0

        position = (player.x, player.y)

        if future.exit_at(player.x, player.y):
            return 1.0

        # builds combinations of possible destinations for all monsters.

        branches = [[]]

        for monster, monster_pos in self.find_both_monsters(future):
            
            options = self.future_monster_moves(future, monster, position)

            new_branches = []

            for branch in branches:
                for destination in options:
                    new_branches.append(
                        branch + [(monster.name, destination)])

            branches = new_branches

        # counts branches where is at least one safe response
        successful = 0

        moves = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (0, 0)]

        for branch in branches:

            #monsters update first, if one reaches our square we cannot escape
            killed_before_moving = False

            for name, monster_pos in branch:
                if monster_pos == position:
                    killed_before_moving = True
                    break

            if killed_before_moving:
                continue

            #look for response that is safe

            for dx, dy in moves:
                nx = player.x + dx
                ny = player.y + dy

                if not (0 <= nx < future.width() and 0 <= ny < future.height()):
                    continue

                if (future.wall_at(nx, ny) or future.explosion_at(nx, ny)):
                    continue

                if (future.bomb_at(nx, ny) and (nx, ny) != position):
                    continue

                safe = True

                for bomb in future.bombs.values():
                    if self.blast(future, nx, ny, bomb):
                        if (bomb.timer <= 2 or not self.blast(future, *position, bomb)):
                            safe = False
                            break

                if not safe:
                    continue

                for name, monster_pos in branch:
                    clearance = 2 if name == "aggressive" else 1

                    if (self.monster_distance((nx, ny), monster_pos) <= clearance):
                        safe = False
                        break

                if safe:
                    successful += 1
                    break

        # short term safety score, hopefully will get 1
        return successful / len(branches)

    def get_future_moves(self, wrld, moves):
        """Keep candidate moves with the best safety score"""

        if len(moves) < 2:
            return moves

        near = False

        # only position is used here
        for monster, position in self.find_both_monsters(wrld):
            if (self.monster_distance((self.x, self.y), position) <= 6 ):
                near = True
                break

        if not near:
            return moves

        # state machine chooses among moves that have same predicted safety

        best_score = -1
        best_moves = []

        for move in moves:
            score = self.future_monster_score(wrld, move)

            if score > best_score:
                best_score = score
                best_moves = [move]

            elif score == best_score:
                best_moves.append(move)

        return best_moves


    def get_features(self,wrld,move,monster_pos,goal,x=None,y=None):
        """Get features for a move"""

        if x is None:
            x = self.x

        if y is None:
            y = self.y

        dx, dy = move

        next_pos = (
            x + dx,
            y + dy
        )

        features = {
            "down": 1 if dy == 1 else 0,
            "monster_distance": 0,
            "danger": 0,
            "exit_progress": 0,
            "escape_options": 0
        }

        # measure against current and predicted positions of the monsters
        monsters = []

        for monster, position in self.find_both_monsters(wrld):
            monsters.append(position)
            monsters.append(self.predict_monster(monster, position, wrld))

        if monsters:
            closest_distance = float("inf")

            for position in monsters:
                distance = self.monster_distance(next_pos, position)
                closest_distance = min(closest_distance,distance)

            features["monster_distance"] = ( closest_distance / max(wrld.width(), wrld.height()))

            if closest_distance <= 2:
                features["danger"] = 1

        # still want to make progress toward exit
        if goal is not None:

            distance_to_exit = self.distance(
                next_pos,
                goal
            )

            max_distance = (
                wrld.width()
                + wrld.height()
            )

            features["exit_progress"] = (self.distance((x, y), goal) - self.distance(next_pos, goal)) / 2.0

        # how many safe neighbors exist
        escape_options = 0

        neighbor_moves = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

        for neighbor_dx, neighbor_dy, in neighbor_moves:
            neighbor_x = next_pos[0] + neighbor_dx
            neighbor_y = next_pos[1] + neighbor_dy

            if not ( 0 <= neighbor_x < wrld.width() and 0 <= neighbor_y < wrld.height() ):
                continue
            
            if (wrld.wall_at(neighbor_x, neighbor_y) or wrld.explosion_at(neighbor_x, neighbor_y) or ( wrld.bomb_at(neighbor_x, neighbor_y))):
                continue

            # if monster_pos is not None:
            #     distance_from_monster = self.monster_distance((neighbor_x, neighbor_y), monster_pos)

            #     if distance_from_monster <= 2:
            #         continue

            # escape_options += 1

            too_close = False

            for position in monsters:
                if self.monster_distance((neighbor_x, neighbor_y), position) <= 2:
                    too_close = True
                    break

            if not too_close:

                escape_options += 1

        features["escape_options"] = escape_options / 8.0

        return features

    def q_value(self,wrld,move,monster_pos,goal,x=None,y=None):
        """Approximate Q value"""

        features = self.get_features(
            wrld,
            move,
            monster_pos,
            goal,
            x,
            y
        )

        q = 0

        for feature in features:

            q += (
                self.weights[feature]
                * features[feature]
            )

        return q

    def best_q_move(
        self,
        wrld,
        monster_pos,
        goal
    ):
        """Pick the safest move using Approximate Q-Learning"""

        moves = self.get_legal_moves(
            wrld,
            self.x,
            self.y
        )

        if not moves:
            return None

        best_move = moves[0]

        best_q = self.q_value(
            wrld,
            best_move,
            monster_pos,
            goal
        )

        for move in moves:

            q = self.q_value(
                wrld,
                move,
                monster_pos,
                goal
            )

            if q > best_q:

                best_q = q
                best_move = move

        return best_move

    def move_safely(self, wrld, move, monster_pos, goal):
        """Command to a safe move"""

        moves = self.get_legal_moves(wrld, self.x, self.y)

        if not moves:
            move = (0,0)

        elif move not in moves:

            move = moves[0]

            best_q = self.q_value(wrld, move, monster_pos, goal)

            for candidate in moves [1:]:

                q = self.q_value(wrld, candidate, monster_pos, goal)

                if q > best_q:
                    best_q = q
                    move = candidate
        # stores information about the action selected, it's reward 
        # is calculated from the wrld observed next turn

        self.previous_features = self.get_features(wrld, move, monster_pos, goal)

        self.previous_weights = self.weights

        self.previous_goal_distance = None

        if goal is not None:

            self.previous_goal_distance = self.distance((self.x, self.y), goal)

        self.previous_margin = self.monster_margin(wrld, (self.x, self.y))

        self.move(move[0], move[1])

        

    def update_weights(
        self,
        reward,
        next_q
    ):
        """Approximate Q-Learning weight update"""

        if self.previous_features is None:
            return

        previous_q = 0.0

        for feature, value in self.previous_features.items():
            previous_q += self.previous_weights[feature] * value

        difference = (reward + self.gamma * next_q - previous_q)

        for feature, value in self.previous_features.items():
            self.previous_weights[feature] += (self.alpha * difference * value)

        self.previous_features = None

    # MEMORY INFO

    def monster_margin(self, wrld, position):
        """Return dustance beyond the closest monsters attack clearance"""

        margin = float("inf")

        for monster, monster_pos in self.find_both_monsters(wrld):
            if monster.name == "aggressive":
                clearance = 2
            else:
                clearance = 1

            distance = self.monster_distance(position, monster_pos)

            margin = min(margin, distance - clearance)

        return margin

    def learn_from_last_move(self, wrld, goal, monster_pos):
        """Reward previous action based on newly observed state"""
        if self.previous_features is None:
            return

        reward = -1

        margin = self.monster_margin(wrld, (self.x, self.y))

        # penalize entering attack range
        if margin <= 0:
            reward -= 25

        elif goal is not None and self.previous_goal_distance is not None:

            distance = self.distance((self.x, self.y), goal)
            reward += 10 * (self.previous_goal_distance - distance)

        if self.previous_margin <= 3 and margin != float("inf"):

            reward += 2 * (margin - self.previous_margin)

        # estimate the future Q-value for update target
        moves = self.get_legal_moves(wrld, self.x, self.y)

        next_q = 0.0

        if moves:
            next_q = self.q_value(wrld, moves[0], monster_pos, goal)

            for move in moves[1:]:

                next_q = max(next_q, self.q_value(wrld, move, monster_pos, goal))

        self.update_weights(reward, next_q)

    def done(self, wrld):
        """Give the final transition a win or loss"""

        if wrld.exit_at(self.x, self.y):
            reward = 100
        else:
            reward = -100

        self.update_weights(reward, 0.0)


    def can_run_up(self, wrld):
        """Check if we can get far enough above the bomb"""

        # bomb range is 4 so we need to get 5 spaces away
        target_y = self.y - 5

        if target_y < 0:
            return False

        # make sure every space above us is open
        for y in range(self.y - 1, target_y - 1, -1):

            if wrld.wall_at(self.x, y):
                return False

        return True

    def choose_bomb_escape(self, wrld, monster_pos):
        """Choose whether going up or right is safer"""

        can_go_up = self.can_run_up(wrld)

        # first bomb cannot go up far enough
        if not can_go_up:
            return "run_right"

        # if there is no monster go up
        if monster_pos is None:
            return "run_up"

        # if monster is at or below us, go up
        # this lets it move toward the bomb instead of chasing us right
        if monster_pos[1] >= self.y:
            return "run_up"

        # where we would end up if we ran up
        up_pos = (
            self.x,
            self.y - 5
        )

        # where we would end up if we ran right
        right_pos = (
            5,
            self.y
        )

        up_distance = self.monster_distance(
            up_pos,
            monster_pos
        )

        right_distance = self.monster_distance(
            right_pos,
            monster_pos
        )

        # otherwise choose whichever gets us farther from smart monster
        if up_distance > right_distance:
            return "run_up"

        return "run_right"

    def emergency_escape(
        self,
        wrld,
        predicted_monster_pos,
        goal
    ):
        """Use Q-learning if monster gets too close during bomb return"""


        if predicted_monster_pos is None:
            return False

        current_pos = (self.x, self.y)

        if self.monster_distance(current_pos, predicted_monster_pos) > 2:
            return False

        move = self.best_q_move(wrld, predicted_monster_pos, goal)

        if move is None:

            self.move_safely(wrld, (0,0), predicted_monster_pos, goal)

            return True

        self.move_safely(wrld, move, predicted_monster_pos, goal)

        return True
       
    def blast(self, wrld, x, y, bomb):
        """Detects if cell is in blast cross"""

        if (x,y) == (bomb.x, bomb.y):
            return True

        for dx, dy in [(0,1), (0, -1), (1, 0), (-1, 0)]:
            for distance in range(1, wrld.expl_range + 1):
                nx = bomb.x + dx * distance
                ny = bomb.y + dy * distance

                if not (0 <= nx < wrld.width() and 0 <= ny < wrld.height()):
                    break
                if (nx, ny) == (x, y):
                    return True

                if wrld.wall_at(nx, ny):
                    break
                
        return False

    def do(self, wrld):

        goal = self.find_exit(wrld)

        monster, monster_pos = self.find_monster(
            wrld
        )

        # use the weights that belong to the closest monster
        # self.weights points to that monster's dict so updates only change its weights
        if monster is not None:
            self.weights = self.weight_sets[monster.name]

        self.learn_from_last_move(wrld, goal, monster_pos)

        predicted_monster_pos = self.predict_monster(
            monster,
            monster_pos,
            wrld
        )

        current_pos = (
            self.x,
            self.y
        )

        if self.state in ("run_up", "run_right") and wrld.bombs:

            outside = True

            for bomb in wrld.bombs.values():

                if self.blast(wrld, self.x, self.y, bomb):
                    outside = False
                    break

            if outside:

                if self.state == "run_up":
                    self.state = "wait_up"
                else:
                    self.state = "wait_right"

                self.move_safely(wrld, (0,0), predicted_monster_pos, goal)

                return

        # go to exit if possible
        if goal is not None and self.y == goal[1]:

            if self.x < goal[0]:
                self.move_safely(wrld, (1, 0), predicted_monster_pos, goal)

            elif self.x > goal[0]:
                self.move_safely(wrld, (-1, 0), predicted_monster_pos, goal)

            return

        # normal movement
        if self.state == "move_down":

            # check for wall first so we do not get stuck avoiding forever
            wall_below = (
                self.y + 1 >= wrld.height()
                or wrld.wall_at(
                    self.x,
                    self.y + 1
                )
            )

            # wall below us so get back to x = 0 and blow it up
            if wall_below:

                # do not walk to the bomb spot or bomb with the aggressive monster right next to us
                # use Q-learning to escape first (checks predicted and current monster position)
                # only for the aggressive monster since the stupid monster does not chase us
                if monster is not None and monster.name == "aggressive":

                    if self.emergency_escape(
                        wrld,
                        predicted_monster_pos,
                        goal
                    ) or self.emergency_escape(
                        wrld,
                        monster_pos,
                        goal
                    ):
                        return

                if self.x > 0:

                    self.move_safely(wrld, (-1, 0), predicted_monster_pos, goal)

                else:

                    self.bomb_y = self.y

                    self.place_bomb()

                    self.move_safely(wrld, (0,0), predicted_monster_pos, goal)

                    # we can escape above or to the right
                    self.state = self.choose_bomb_escape(
                        wrld,
                        predicted_monster_pos
                    )

                    self.timer = 0

                return

            moves = self.get_legal_moves(wrld, self.x, self.y)

            if (0, 1) in moves:

                features = self.get_features(wrld, (0,1), monster_pos, goal)

                if features["danger"] == 0:

                    self.move_safely(wrld, (0,1), predicted_monster_pos, goal)

                    return

            move = self.best_q_move(wrld, predicted_monster_pos, goal)

            if move is None:
                move = (0,0)

            self.move_safely(wrld, move, predicted_monster_pos, goal)

        # run right away from bomb
        elif self.state == "run_right":

            self.timer += 1

            if self.x < 5:

                self.move_safely(wrld, (1, 0), predicted_monster_pos, goal)

            else:
                self.move_safely(wrld, (0,0), predicted_monster_pos, goal)
                self.state = "wait_right"

        # run above the bomb
        elif self.state == "run_up":

            self.timer += 1

            # need to be 5 spaces above bomb because range is 4
            if self.y > self.bomb_y - 5:

                self.move_safely(wrld, (0, -1), predicted_monster_pos, goal)

            else:

                
                self.move_safely(wrld, (0,0), predicted_monster_pos, goal)
                self.state = "wait_up"

        # wait after running right
        elif self.state == "wait_right":

            self.timer += 1

            self.move_safely(wrld, (0, 0), predicted_monster_pos, goal)

            if self.timer >= 12:
                self.state = "move_left"

        # wait after running up
        elif self.state == "wait_up":

            self.timer += 1

            self.move_safely(wrld, (0, 0), predicted_monster_pos, goal)

            if self.timer >= 12:
                self.state = "move_back_down"

        # go back left to the hole
        elif self.state == "move_left":

            # if monster gets really close use Q-learning to escape
            if self.emergency_escape(
                wrld,
                predicted_monster_pos,
                goal
            ):
                return

            if self.x > 0:

                self.move_safely(wrld, (-1, 0), predicted_monster_pos, goal)

            else:

                self.state = "move_down"
                self.move_safely(wrld, (0,0), predicted_monster_pos, goal)

        # go back down to the hole after escaping above
        elif self.state == "move_back_down":

            # if monster gets really close use Q-learning to escape
            if self.emergency_escape(
                wrld,
                predicted_monster_pos,
                goal
            ):
                return

            if self.y < self.bomb_y:

                if wrld.wall_at(self.x, self.y + 1):
                    self.move_safely(wrld, (-1, 0), predicted_monster_pos, goal)

                else:
                    self.move_safely(wrld, (0, 1), predicted_monster_pos, goal)

            else:

                self.move_safely(wrld, (0,0), predicted_monster_pos, goal)
                self.state = "move_down"


# Create the game
g = Game.fromfile('map.txt', sprite_dir='../../Bomberman/sprites/')
g.add_monster(StupidMonster("stupid", # name
                            "S",      # avatar
                            3, 5,     # position
))
g.add_monster(SelfPreservingMonster("aggressive", # name
                                    "A",          # avatar
                                    3, 13,        # position
                                    2             # detection range
))

# TODO Add your character
g.add_character(QCharacter("me", # name
                              "C",  # avatar
                              0, 0  # position
))

# Run!
g.go(50)