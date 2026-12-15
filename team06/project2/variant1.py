# This is necessary to find the main code
import sys
sys.path.insert(0, '../../Bomberman')
sys.path.insert(1, '..')

# Import necessary stuff
from game import Game
from entity import CharacterEntity


# TODO This is your code!

class QCharacter(CharacterEntity):
    def __init__(self, name, avatar, x, y):
        super().__init__(name, avatar, x, y)

        # Approximate Q-Learning
        self.alpha = 0.2
        self.gamma = 0.9

        self.weights = {
            "down": 1.0,
            "right": 0.5,
            "left": 0.5
        }

        # Used for bombing walls
        self.state = "move_down"
        self.timer = 0

    def get_features(self, move):
        """Get features for a move"""

        dx, dy = move

        features = {
            "down": 1 if dy == 1 else 0,
            "right": 1 if dx == 1 else 0,
            "left": 1 if dx == -1 else 0
        }

        return features

    def q_value(self, move):
        """Approximate Q value"""

        features = self.get_features(move)

        q = 0

        for feature in features:
            q += self.weights[feature] * features[feature]

        return q

    def get_legal_moves(self, wrld, x, y):
        """Find moves we are allowed to make"""

        moves = [
            (0, 1),
            (1, 0),
            (-1, 0)
        ]

        legal_moves = []

        for dx, dy in moves:

            nx = x + dx
            ny = y + dy

            if 0 <= nx < wrld.width() and 0 <= ny < wrld.height():

                if not wrld.wall_at(nx, ny):
                    legal_moves.append((dx, dy))

        return legal_moves

    def best_q_move(self, wrld):
        """Pick the move with the highest Q value"""

        moves = self.get_legal_moves(
            wrld,
            self.x,
            self.y
        )

        if not moves:
            return None

        best_move = moves[0]
        best_q = self.q_value(best_move)

        for move in moves:

            q = self.q_value(move)

            if q > best_q:
                best_q = q
                best_move = move

        return best_move

    def update_weights(self, wrld, move, reward):
        """Approximate Q-Learning weight update"""

        features = self.get_features(move)

        current_q = self.q_value(move)

        # figure out where this move takes us
        next_x = self.x + move[0]
        next_y = self.y + move[1]

        next_moves = self.get_legal_moves(
            wrld,
            next_x,
            next_y
        )

        # find the best Q value from the next state
        next_q = 0

        if next_moves:
            next_q = max(
                self.q_value(next_move)
                for next_move in next_moves
            )

        # Q-learning difference
        difference = (
            reward
            + self.gamma * next_q
            - current_q
        )

        # update every feature that was used
        for feature in features:

            self.weights[feature] += (
                self.alpha
                * difference
                * features[feature]
            )

    def find_exit(self, wrld):
        """Find the exit"""

        for x in range(wrld.width()):
            for y in range(wrld.height()):

                if wrld.exit_at(x, y):
                    return (x, y)

        return None

    def do(self, wrld):

        goal = self.find_exit(wrld)

        # forgot to add this at first but go to the exit if possible
        if goal is not None and self.y == goal[1]:

            if self.x < goal[0]:
                self.move(1, 0)

            elif self.x > goal[0]:
                self.move(-1, 0)

            return

        # move to the next wall
        if self.state == "move_down":

            # no wall below us so Q-learning picks our move
            if (
                self.y + 1 < wrld.height()
                and not wrld.wall_at(
                    self.x,
                    self.y + 1
                )
            ):

                move = self.best_q_move(wrld)

                if move is not None:

                    # reward moving down more than sideways
                    if move == (0, 1):
                        reward = 5
                    else:
                        reward = 1

                    self.update_weights(
                        wrld,
                        move,
                        reward
                    )

                    self.move(
                        move[0],
                        move[1]
                    )

            # wall below us we blow it up
            else:

                self.place_bomb()

                self.state = "run_right"
                self.timer = 0

        # run away from bomb so we do not die
        elif self.state == "run_right":

            self.timer += 1

            if self.x < 5:

                move = (1, 0)

                self.update_weights(
                    wrld,
                    move,
                    2
                )

                self.move(1, 0)

            else:
                self.state = "wait"

        # wait for bomb to explode so we don't die
        elif self.state == "wait":

            self.timer += 1
            self.move(0, 0)

            if self.timer >= 12:
                self.state = "move_left"

        # go back to the hole we made to go down
        elif self.state == "move_left":

            if self.x > 0:

                move = (-1, 0)

                self.update_weights(
                    wrld,
                    move,
                    2
                )

                self.move(-1, 0)

            else:
                self.state = "move_down"


# Create the game
g = Game.fromfile('map.txt')

# TODO Add your character
g.add_character(QCharacter("me", # name
                           "C",  # avatar
                           0, 0  # position
))

# Run!
g.go(1)