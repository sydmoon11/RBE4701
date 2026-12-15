# This is necessary to find the main code
import sys
sys.path.insert(0, '../../Bomberman')
sys.path.insert(1, '..')

# Import necessary stuff
import random
from game import Game
from entity import CharacterEntity
from monsters.stupid_monster import StupidMonster


# TODO This is your code!

class QCharacter(CharacterEntity):

    def __init__(self, name, avatar, x, y, danger_radius=4):
        super().__init__(name, avatar, x, y)

        # Approximate Q-Learning
        self.alpha = 0.2
        self.gamma = 0.9

        self.weights = {
            "down": 1.0,
            "up": 0.0,
            "right": 0.5,
            "left": 0.5,
            "monster_distance": 4.0,
            "danger": -10.0
        }

        # Used for bombing walls
        self.state = "move_down"
        self.timer = 0

        # remember what row we put the bomb on
        self.bomb_y = 0

        # how close the monster can get before we run away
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

    def too_close(self, pos, monster_pos):
        """Check if a spot is too close to the monster"""

        if monster_pos is None:
            return False

        return max(
            abs(pos[0] - monster_pos[0]),
            abs(pos[1] - monster_pos[1])
        ) <= 1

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

                if wrld.monsters_at(x, y):
                    return (x, y)

        return None

    def get_features(self, wrld, move, monster_pos, x=None, y=None):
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
            "up": 1 if dy == -1 else 0,
            "right": 1 if dx == 1 else 0,
            "left": 1 if dx == -1 else 0,
            "monster_distance": 0,
            "danger": 0
        }

        if monster_pos is not None:

            new_distance = self.monster_distance(
                next_pos,
                monster_pos
            )

            # bigger value if this move gets us farther away
            features["monster_distance"] = (
                new_distance
                / (wrld.width() + wrld.height())
            )

            # really bad if we are still too close
            if new_distance <= self.danger_radius:
                features["danger"] = 1

        return features

    def q_value(self, wrld, move, monster_pos, x=None, y=None):
        """Approximate Q value"""

        features = self.get_features(
            wrld,
            move,
            monster_pos,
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

    def get_legal_moves(self, wrld, x, y, monster_pos=None):
        """Find moves we are allowed to make"""

        moves = [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0)
        ]

        legal_moves = []

        # moves that also do not put us next to the monster
        safe_moves = []

        for dx, dy in moves:

            nx = x + dx
            ny = y + dy

            if 0 <= nx < wrld.width() and 0 <= ny < wrld.height():

                if not wrld.wall_at(nx, ny) and not wrld.explosion_at(nx, ny):
                    legal_moves.append((dx, dy))

                    if not self.too_close((nx, ny), monster_pos):
                        safe_moves.append((dx, dy))

        # only use the safe moves if there are any, otherwise we would get stuck
        if safe_moves:
            return safe_moves

        return legal_moves

    def best_q_move(self, wrld, monster_pos):
        """Pick the move with the highest Q value"""

        moves = self.get_legal_moves(
            wrld,
            self.x,
            self.y,
            monster_pos
        )

        if not moves:
            return None

        best_move = moves[0]

        best_q = self.q_value(
            wrld,
            best_move,
            monster_pos
        )

        for move in moves:

            q = self.q_value(
                wrld,
                move,
                monster_pos
            )

            if q > best_q:

                best_q = q
                best_move = move

        return best_move

    def move_safely(self, wrld, dx, dy, monster_pos):
        """Make the move unless it puts us next to the monster, then step away instead"""

        next_pos = (
            self.x + dx,
            self.y + dy
        )

        if not self.too_close(next_pos, monster_pos):
            self.move(dx, dy)
            return

        moves = self.get_legal_moves(
            wrld,
            self.x,
            self.y,
            monster_pos
        )

        if not moves:
            self.move(0, 0)
            return

        # pick the move that gets us farthest from the monster
        best_move = moves[0]
        best_distance = -1

        for move in moves:

            move_pos = (
                self.x + move[0],
                self.y + move[1]
            )

            move_distance = self.monster_distance(
                move_pos,
                monster_pos
            )

            if move_distance > best_distance:

                best_distance = move_distance
                best_move = move

        self.move(best_move[0], best_move[1])

    def update_weights(self, wrld, move, reward, monster_pos):
        """Approximate Q-Learning weight update"""

        features = self.get_features(
            wrld,
            move,
            monster_pos
        )

        current_q = self.q_value(
            wrld,
            move,
            monster_pos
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

        # update every feature used by the move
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

        # if monster is gone either direction works
        if monster_pos is None:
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

        up_distance = self.distance(
            up_pos,
            monster_pos
        )

        right_distance = self.distance(
            right_pos,
            monster_pos
        )

        # choose whichever gets us farther away
        if up_distance > right_distance:
            return "run_up"

        return "run_right"

    def do(self, wrld):

        goal = self.find_exit(wrld)
        monster_pos = self.find_monster(wrld)

        current_pos = (
            self.x,
            self.y
        )

        # only worry about monster while we are normally moving
        # if we placed a bomb already we need to finish running away first
        if self.state == "move_down":

            # if monster is really close just get as far away as possible
            if (
                monster_pos is not None
                and self.monster_distance(
                    current_pos,
                    monster_pos
                ) <= 2
            ):

                moves = self.get_legal_moves(
                    wrld,
                    self.x,
                    self.y,
                    monster_pos
                )

                if moves:

                    best_move = moves[0]
                    best_distance = -1

                    for move in moves:

                        move_pos = (
                            self.x + move[0],
                            self.y + move[1]
                        )

                        move_distance = self.monster_distance(
                            move_pos,
                            monster_pos
                        )

                        if move_distance > best_distance:

                            best_distance = move_distance
                            best_move = move

                    self.move(
                        best_move[0],
                        best_move[1]
                    )

                else:
                    self.move(0, 0)

                return

            if (
                monster_pos is not None
                and self.monster_distance(
                    current_pos,
                    monster_pos
                ) <= self.danger_radius
            ):

                # Q-learning picks how we should get away
                move = self.best_q_move(
                    wrld,
                    monster_pos
                )

                if move is not None:

                    next_pos = (
                        self.x + move[0],
                        self.y + move[1]
                    )

                    old_distance = self.monster_distance(
                        current_pos,
                        monster_pos
                    )

                    new_distance = self.monster_distance(
                        next_pos,
                        monster_pos
                    )

                    # getting farther away is really good
                    if new_distance > old_distance:
                        reward = 10

                    # staying the same distance is not great
                    elif new_distance == old_distance:
                        reward = -5

                    # getting closer is really bad
                    else:
                        reward = -15

                    # definitely do not want the monster right next to us
                    if new_distance <= 1:
                        reward -= 20

                    self.update_weights(
                        wrld,
                        move,
                        reward,
                        monster_pos
                    )

                    self.move(
                        move[0],
                        move[1]
                    )

                return

        # go to the exit if possible
        if goal is not None and self.y == goal[1]:

            if self.x < goal[0]:
                self.move_safely(wrld, 1, 0, monster_pos)

            elif self.x > goal[0]:
                self.move_safely(wrld, -1, 0, monster_pos)

            return

        # move to the next wall
        if self.state == "move_down":

            # no wall below us we move down
            if (
                self.y + 1 < wrld.height()
                and not wrld.wall_at(
                    self.x,
                    self.y + 1
                )
            ):

                move = (0, 1)

                self.update_weights(
                    wrld,
                    move,
                    5,
                    monster_pos
                )

                self.move_safely(wrld, 0, 1, monster_pos)

            # wall below us so get back to x = 0 first
            else:

                if self.x > 0:

                    self.move_safely(wrld, -1, 0, monster_pos)

                # once we are at x = 0 blow it up
                else:

                    self.bomb_y = self.y

                    self.place_bomb()

                    # choose up or right depending on monster position
                    self.state = self.choose_bomb_escape(
                        wrld,
                        monster_pos
                    )

                    self.timer = 0

        # run right away from bomb
        elif self.state == "run_right":

            self.timer += 1

            if self.x < 5:

                move = (1, 0)

                self.update_weights(
                    wrld,
                    move,
                    2,
                    monster_pos
                )

                self.move(1, 0)

            else:
                self.state = "wait_right"

        # run above the bomb
        elif self.state == "run_up":

            self.timer += 1

            if self.y > self.bomb_y - 5:

                move = (0, -1)

                self.update_weights(
                    wrld,
                    move,
                    2,
                    monster_pos
                )

                self.move(0, -1)

            else:
                self.state = "wait_up"

        # wait after running right
        elif self.state == "wait_right":

            self.timer += 1

            self.move(0, 0)

            if self.timer >= 12:
                self.state = "move_left"

        # wait after running up
        elif self.state == "wait_up":

            self.timer += 1

            self.move(0, 0)

            if self.timer >= 12:
                self.state = "move_back_down"

        # go back to the hole we made
        elif self.state == "move_left":

            if self.x > 0:

                move = (-1, 0)

                self.update_weights(
                    wrld,
                    move,
                    2,
                    monster_pos
                )

                self.move_safely(wrld, -1, 0, monster_pos)

            else:
                self.state = "move_down"

        # go back down after escaping above
        elif self.state == "move_back_down":

            if self.y < self.bomb_y:

                move = (0, 1)

                self.update_weights(
                    wrld,
                    move,
                    2,
                    monster_pos
                )

                self.move_safely(wrld, 0, 1, monster_pos)

            else:
                self.state = "move_down"


# Create the game

# random.seed(123)

g = Game.fromfile('map.txt')

g.add_monster(
    StupidMonster(
        "stupid", # name
        "S",      # avatar
        3, 9      # position
    )
)

# TODO Add your character
g.add_character(
    QCharacter(
        "me", # name
        "C",  # avatar
        0, 0, # position
        danger_radius=4
    )
)

# Run!
g.go(1)