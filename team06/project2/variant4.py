# This is necessary to find the main code
import sys
sys.path.insert(0, '../../Bomberman')
sys.path.insert(1, '..')

# Import necessary stuff
import random
from game import Game
from entity import CharacterEntity
from monsters.selfpreserving_monster import SelfPreservingMonster


# TODO This is your code!

class QCharacter(CharacterEntity):
    """Approximate Q learning"""

    def __init__(self, name, avatar, x, y, danger_radius=5):
        super().__init__(name, avatar, x, y)

        # Approximate Q-Learning
        self.alpha = 0.2 # size of each weight
        self.gamma = 0.9 # importance of future rewards

        # Q(s, a) is the weighted sum of the features below
        self.weights = {
            "down": 1.0,
            "monster_distance": 5.0,
            "danger": -12.0,
            "exit_progress": 2.0,
            "escape_options": 5.0
        }

        # Used for bombing walls
        self.state = "move_down"
        self.timer = 0

        # remember what row we put the bomb on
        self.bomb_y = 0

        # smart monster so we give it a little more space
        self.danger_radius = danger_radius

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

    def find_monster(self, wrld):
        """Find the monster"""

        for x in range(wrld.width()):
            for y in range(wrld.height()):

                monsters = wrld.monsters_at(
                    x,
                    y
                )

                if monsters:
                    return monsters[0], (x, y)

        return None, None

    def predict_monster(self, monster, monster_pos):
        """Predict where the smart monster is going next"""

        if monster is None or monster_pos is None:
            return monster_pos

        dx = getattr(
            monster,
            "dx",
            0
        )

        dy = getattr(
            monster,
            "dy",
            0
        )

        predicted_pos = (
            monster_pos[0] + dx,
            monster_pos[1] + dy
        )

        return predicted_pos

    def get_legal_moves(self, wrld, x, y):
        """Find moves we are allowed to make"""

        monster, monster_pos = self.find_monster(wrld)

        predicted_pos = self.predict_monster(monster, monster_pos)

        moves = [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
            (0,0)
        ]

        legal_moves = []
        escape_moves = [] # emergency escape
        best_escape = -1

        for dx, dy in moves:

            nx = x + dx
            ny = y + dy
            next_pos = (nx, ny)

            # reject invalid cells

            if not (0 <= nx < wrld.width() and 0 <= ny < wrld.height()):
                continue
            
            if  (wrld.wall_at(nx, ny) or wrld.explosion_at(nx, ny) or wrld.monsters_at(nx, ny)):
                continue

            if predicted_pos is not None:
                if next_pos == predicted_pos:
                #if self.monster_distance((nx, ny), predicted_pos) <= 2:
                    continue

            if wrld.bomb_at(nx, ny) and next_pos != (x,y):
                continue

            # avoid bomb blast, dont blow up
            danger = False

            for bomb in wrld.bombs.values():
                if self.blast(wrld, nx, ny, bomb):
                    if (bomb.timer <= 1 or not self.blast(wrld, x, y, bomb)):
                        danger = True
                        break

            if danger:
                continue

            #aggressive can detect and attack within 2 cells
            too_close = False
            
            if monster_pos is not None:
                if self.monster_distance(next_pos, monster_pos) <= 2:
                    too_close = True

            if predicted_pos is not None:
                if self.monster_distance(next_pos, predicted_pos) <= 2:
                    too_close = True

            if not too_close:
                legal_moves.append((dx, dy))

            # keep the furthest options from the monster as a fallback just in case

            escape_distance = 10

            if predicted_pos is not None:
                escape_distance = self.monster_distance(next_pos, predicted_pos)

            if escape_distance > best_escape:
                best_escape = escape_distance
                escape_moves = [(dx, dy)]

            elif escape_distance == best_escape:
                escape_moves.append((dx, dy))

        if legal_moves:
            return legal_moves

        return escape_moves

    def get_features(
        self,
        wrld,
        move,
        monster_pos,
        goal,
        x=None,
        y=None
    ):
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

        # farther from smart monster is better
        if monster_pos is not None:

            distance_from_monster = self.monster_distance(
                next_pos,
                monster_pos
            )

            features["monster_distance"] = (
                distance_from_monster
                / max(
                    wrld.width(),
                    wrld.height()
                )
            )

            # really bad if monster can get us soon
            if distance_from_monster <= 2:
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

            features["exit_progress"] = (
                1
                - distance_to_exit / max_distance
            )

        escape_options = 0

        neighbor_moves = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

        for neighbor_dx, neighbor_dy, in neighbor_moves:
            neighbor_x = next_pos[0] + neighbor_dx
            neighbor_y = next_pos[1] + neighbor_dy

            if not ( 0 <= neighbor_x < wrld.width() and 0 <= neighbor_y < wrld.height() ):
                continue
            
            if (wrld.wall_at(neighbor_x, neighbor_y) or wrld.explosion_at(neighbor_x, neighbor_y) or ( wrld.bomb_at(neighbor_x, neighbor_y))):
                continue

            if monster_pos is not None:
                distance_from_monster = self.monster_distance((neighbor_x, neighbor_y), monster_pos)

                if distance_from_monster <= 2:
                    continue

            escape_options += 1

        features["escape_options"] = escape_options / 8.0

        return features

    def q_value(
        self,
        wrld,
        move,
        monster_pos,
        goal,
        x=None,
        y=None
    ):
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
        """issue a move or replace it with the best safe move"""

        moves = self.get_legal_moves(wrld, self.x, self.y)

        # q values select the strongest available replacement
        if move not in moves:
            if not moves:
                self.move(0,0)
                return

            move = moves[0]

            best_q = self.q_value(wrld, move, monster_pos, goal)

            for candidate in moves[1:]:
                q = self.q_value(wrld, candidate, monster_pos, goal)

                if q > best_q:
                    best_q = q
                    move = candidate

        self.move(move[0], move[1])

    def update_weights(
        self,
        wrld,
        move,
        reward,
        monster_pos,
        goal
    ):
        """Approximate Q-Learning weight update"""

        features = self.get_features(
            wrld,
            move,
            monster_pos,
            goal
        )

        current_q = self.q_value(
            wrld,
            move,
            monster_pos,
            goal
        )

        next_x = self.x + move[0]
        next_y = self.y + move[1]

        next_moves = self.get_legal_moves(
            wrld,
            next_x,
            next_y
        )

        next_q = 0

        if next_moves:

            next_q = max(
                self.q_value(
                    wrld,
                    next_move,
                    monster_pos,
                    goal,
                    next_x,
                    next_y
                )
                for next_move in next_moves
            )

        # Q-learning difference
        difference = (
            reward
            + self.gamma * next_q
            - current_q
        )

        # update every feature
        for feature in features:

            self.weights[feature] += (
                self.alpha
                * difference
                * features[feature]
            )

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

        current_pos = (
            self.x,
            self.y
        )

        # only interrupt bomb return if monster is very close
        if self.monster_distance(
            current_pos,
            predicted_monster_pos
        ) > 2:
            return False

        move = self.best_q_move(
            wrld,
            predicted_monster_pos,
            goal
        )

        if move is None:
            return False

        next_pos = (
            self.x + move[0],
            self.y + move[1]
        )

        old_distance = self.monster_distance(
            current_pos,
            predicted_monster_pos
        )

        new_distance = self.monster_distance(
            next_pos,
            predicted_monster_pos
        )

        # getting farther away is really good
        if new_distance > old_distance:
            reward = 15

        # staying same distance is bad
        elif new_distance == old_distance:
            reward = -5

        # getting closer is really bad
        else:
            reward = -20

        # monster is way too close
        if new_distance <= 1:
            reward -= 25

        self.update_weights(
            wrld,
            move,
            reward,
            predicted_monster_pos,
            goal
        )

        self.move_safely(wrld, move, predicted_monster_pos, goal)

        return True

    def blast(self, wrld, x, y, bomb):
        """dont blow up"""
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
        """choose action"""

        goal = self.find_exit(wrld)

        monster, monster_pos = self.find_monster(
            wrld
        )

        predicted_monster_pos = self.predict_monster(
            monster,
            monster_pos
        )

        current_pos = (
            self.x,
            self.y
        )
        # run from bomb, stop running when out of blast area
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

            # no wall below us so now worry about smart monster
            if (
                predicted_monster_pos is not None
                and self.monster_distance(
                    current_pos,
                    predicted_monster_pos
                ) <= self.danger_radius
            ):

                # Q-learning decides how to escape smart monster
                move = self.best_q_move(
                    wrld,
                    predicted_monster_pos,
                    goal
                )

                if move is not None:

                    next_pos = (
                        self.x + move[0],
                        self.y + move[1]
                    )

                    old_distance = self.monster_distance(
                        current_pos,
                        predicted_monster_pos
                    )

                    new_distance = self.monster_distance(
                        next_pos,
                        predicted_monster_pos
                    )

                    # getting farther away is really good
                    if new_distance > old_distance:
                        reward = 15

                    # staying same distance is bad
                    elif new_distance == old_distance:
                        reward = -5

                    # getting closer to smart monster is really bad
                    else:
                        reward = -20

                    # monster is way too close
                    if new_distance <= 1:
                        reward -= 25

                    self.update_weights(
                        wrld,
                        move,
                        reward,
                        predicted_monster_pos,
                        goal
                    )

                    self.move_safely(wrld, move, predicted_monster_pos, goal)

                return

            # monster is far enough away so keep going down
            self.move_safely(wrld, (0, 1), predicted_monster_pos, goal)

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

g.add_monster(SelfPreservingMonster("aggressive", # name
                                    "A",          # avatar
                                    3, 13,        # position
                                    2             # detection range
))

# TODO Add your character
g.add_character(QCharacter("me", # name
                              "C",  # avatar
                              0, 0, # position
                            danger_radius=5
))

# Run!
g.go(1)
