# This is necessary to find the main code
import sys
sys.path.insert(0, '../../Bomberman')
sys.path.insert(1, '..')

# Import necessary stuff
import random
from queue import PriorityQueue
from game import Game
from entity import CharacterEntity
from monsters.stupid_monster import StupidMonster
from monsters.selfpreserving_monster import SelfPreservingMonster

# TODO This is your code!

# note: my initial idea was to make a state machine capable of determining what 
# monster was stupid and smart, after completing it I realize that doesnt
# work for a number of reasons. I am leaving the modified state machine,
# i probably just wont call expectimax. sadly. this took hours and im sad


# note 2: i changed the state machine. at the very bottom, commented
# "IMPORTANT" there is a monster_type, change that to "stupid",
# "smart" or "aggreesive". this will adjust the state machine to use
# expectimax or minimax accordingly. its 2:40 am and im tired gn

class StateMachine(CharacterEntity):
    
    STATE_NAVIGATE = "Navigate" # uses a*
    STATE_RUN_AWAY_STUPID = "Run_Away_Stupid" # uses expectimax
    STATE_RUN_AWAY_SMART = "Run_Away_Smart" # uses minimax / alpha/beta pruing

    def __init__(self, name, avatar, x, y, monster_type, danger_radius=4, depth_limit=2):
        super().__init__(name, avatar, x, y)
        self.state = self.STATE_NAVIGATE
        self.monster_type = monster_type
        self.danger_radius = danger_radius
        self.depth_limit = depth_limit
        self.monster_direction = (0,0)
        

    # setup

    def distance(self, p1, p2):
        """g(n) / manhattan distance"""
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def monster_distance(self, p1, p2):
        """distance to monster"""
        return max(abs(p1[0]-p2[0]), abs(p1[1] - p2[1])
        )

    def find_exit(self, wrld):
        """Locate Exit"""
        for x in range(wrld.width()):
            for y in range(wrld.height()):
                if wrld.exit_at(x, y):
                    return (x,y)
        return None

    def find_monster(self, wrld): # changed to add an array for var 5
        """Locate Monster"""
        found = []

        for x in range(wrld.width()):
            for y in range(wrld.height()):
                for monster in wrld.monsters_at(x,y) or []:
                    found.append((monster, (x,y)))
                
        return found

    def get_legal_moves(self, wrld, pos):
        """allowed moves to neighbors"""
        x, y = pos
        moves = [(0,1), (0,-1), (1,0), (-1,0), (1,1), (1, -1), (-1, 1), (-1, -1)] #CHecking all 8 surrounding
        legal = []
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if 0 <= nx < wrld.width() and 0 <= ny < wrld.height():
                if not wrld.wall_at(nx, ny):
                    legal.append((dx, dy))
        return legal

    def get_monster_moves(self,wrld,position):
        """Possible moves for monster including diagonals"""

        x,y = position
        legal = []

        for dx in [-1,0,1]:
            for dy in [-1,0,1]:
                next_x = x+dx
                next_y = y + dy

                if 0 <= next_x < wrld.width() and 0 <= next_y < wrld.height():
                    if not wrld.wall_at(next_x,next_y):
                        legal.append((dx, dy))
        return legal

    def eval_board(self, b_pos, m_pos, exit_pos):
        """Cut off search for minimax"""
        if b_pos == exit_pos:
            return 100000

        distance_monster = self.monster_distance(b_pos, m_pos)
        if distance_monster <= 1:
            return -100000
        if distance_monster == 2:
            return -5000

        return (distance_monster * 100) - self.distance(b_pos, exit_pos) * 10

    ####################################################
    # STATE 1: NAVIGATION W/ A* (pasted from variant 1)#
    ####################################################

    def get_neighbors(self, wrld, current):
        """Finding valid neighbors horizontally and vertically"""

        x, y = current

        moves = [(0,1), (0,-1,), (1,0), (-1,0)] #CHecking N,S,E,W
        neighbors = []
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if 0 <= nx < wrld.width() and 0 <= ny < wrld.height():
                if not wrld.wall_at(nx, ny):
                    neighbors.append((nx,ny))
        return neighbors

    def astar_search(self, wrld, start, goal):
        """Search mechanics for a*"""

        frontier = PriorityQueue()
        frontier.put((0, start))
        came_from = {}
        cost_so_far = {}
        came_from[start] = None
        cost_so_far[start] = 0

        while not frontier.empty():
            _, current = frontier.get()

            if current == goal:
                break

            for neighbor in self.get_neighbors(wrld, current):
                new_cost = cost_so_far[current] + 1
                if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                    cost_so_far[neighbor] = new_cost
                    priority = new_cost + self.distance(goal, neighbor)
                    frontier.put((priority, neighbor))
                    came_from[neighbor] = current

        if goal not in came_from:
            return []

        path = []
        curr = goal
        while curr != start:
            path.append(curr)
            curr = came_from[curr]
        path.reverse()

        return path

    ##########################################################
    # STATE 2: NAVIGATION W/ Expectimax (useless for this :( #
    ##########################################################

    def run_away_state(self, wrld, b_pos, m_pos, exit_pos):
        """reward system"""

        if b_pos == exit_pos:
            return 1000

        distance_to_monster = self.distance(b_pos, m_pos)
        if distance_to_monster == 0:
            return -1000

        score = (distance_to_monster * 100) - self.distance(b_pos, exit_pos)

        return score

    def max_value(self, wrld, b_pos, m_pos, exit_pos, depth):

        if depth >= self.depth_limit or b_pos == exit_pos or b_pos == m_pos:
            return self.run_away_state(wrld, b_pos, m_pos, exit_pos)

        v = float('-inf')
        moves = self.get_legal_moves(wrld, b_pos)

        for dx, dy in moves:
            next_b_pos = (b_pos[0] + dx, b_pos[1] + dy)

            v = max(v, self.expected_value(wrld, next_b_pos, m_pos, exit_pos, depth + 1))

        return v

    def expected_value(self, wrld, b_pos, m_pos, exit_pos, depth):

        if b_pos == exit_pos or b_pos == m_pos:
            return self.run_away_state(wrld, b_pos, m_pos, exit_pos)

        monster_moves = self.get_monster_moves(wrld, m_pos)
        if not monster_moves:
            return self.max_value(wrld, b_pos, m_pos, exit_pos, depth)

        v = 0
        probability = 1 / len(monster_moves)

        for dx, dy in monster_moves:
            next_monster_pos = (m_pos[0] + dx, m_pos[1] + dy)
            v += probability * self.max_value(wrld, b_pos, next_monster_pos, exit_pos, depth)
        return v

    def expectimax(self, wrld, b_pos, m_pos, exit_pos): 
        best_action = (0,0)
        best_value = float ('-inf')

        for dx, dy in self.get_legal_moves(wrld, b_pos):
            next_b_pos = (b_pos[0] + dx, b_pos[1] + dy)
            value = self.expected_value(wrld, next_b_pos, m_pos, exit_pos, depth=1)
            if value > best_value:
                best_value = value
                best_action = (dx, dy)

        return best_action

    ####################################################
    # STATE 3: NAVIGATION W/ Minimax a/b pruning WIP   #
    ####################################################

    def minimax_max(self, wrld, b_pos, m_pos, exit_pos, depth, alpha, beta):
        if depth >= self.depth_limit or b_pos == exit_pos or b_pos == m_pos or self.monster_distance(b_pos, m_pos) <= 1:
            return self.eval_board(b_pos, m_pos, exit_pos)

        v = float ('-inf')
        for dx, dy in self.get_legal_moves(wrld, b_pos):
            next_b = (b_pos[0] + dx, b_pos[1] + dy)
            v = max(v, self.minimax_min(wrld,next_b, m_pos, exit_pos, depth +1, alpha, beta))
            if v >= beta:
                return v
            alpha = max(alpha, v)

        return v
    
    def minimax_min(self, wrld, b_pos, m_pos, exit_pos, depth, alpha, beta):
        if b_pos == exit_pos or self.monster_distance(b_pos, m_pos) <= 1:
            return self.eval_board(b_pos, m_pos, exit_pos)

        v = float ('inf')
        # moves = self.get_monster_moves(wrld, m_pos)
        if self.monster_type == "aggressive" and self.monster_distance(b_pos, m_pos) <= 2:
            dx = b_pos[0] - m_pos[0]
            dy = b_pos[1] - m_pos[1]

            if dx != 0:
                dx = dx // abs(dx)
            if dy != 0:
                dy = dy // abs(dy)
            moves = [(dx, dy)]

        else:
            # moves = self.get_monster_moves(wrld, m_pos)
            dx, dy = self.monster_direction

            next_x = m_pos[0] + dx
            next_y = m_pos[1] + dy

            if (
                0 <= next_x < wrld.width()
                and 0 <= next_y < wrld.height()
                and not wrld.wall_at(next_x, next_y)
            ):
                moves = [(dx, dy)]
            else:
                moves = self.get_monster_moves(wrld, m_pos)

        if not moves:
            return self.eval_board(b_pos, m_pos, exit_pos)
        
        for dx, dy in moves:
            next_m = (m_pos[0] + dx, m_pos[1] + dy)
            v = min(v, self.minimax_max(wrld, b_pos, next_m, exit_pos, depth +1, alpha, beta))
            if v <= alpha:
                return v
            beta = min(beta, v)
                    
        return v

    def minimax(self, wrld, b_pos, m_pos, exit_pos):

        legal_moves = self.get_legal_moves(wrld, b_pos)

        safe_moves = []

        for dx, dy in legal_moves:
            next_b = (b_pos[0] + dx, b_pos[1] + dy)

            if self.monster_distance(next_b, m_pos) > 1:
                safe_moves.append((dx, dy))

        if safe_moves:
            legal_moves = safe_moves
        else:
            legal_moves = [
                (dx, dy) for dx, dy in legal_moves
                if (b_pos[0] + dx, b_pos[1] + dy) != m_pos
            ]

        best_action = (0,0)
        best_v = float('-inf')
        best_options = -1

        alpha = float('-inf')
        beta = float('inf')

        for dx, dy in legal_moves:
            next_b = (b_pos[0] + dx, b_pos[1] + dy)
            v = self.minimax_min(wrld, next_b, m_pos, exit_pos, depth=1, alpha=alpha, beta=beta)
            options = len(self.get_legal_moves(wrld, next_b))

            if v > best_v or (v == best_v and options > best_options):
                best_v = v
                best_options = options
                best_action = (dx, dy)
            alpha = max(alpha, best_v)
            
        return best_action

    def check_move_multiple_monsters(self, wrld, b_pos, chosen_move, monsters, exit_pos): # NEW FCN FOR VAR 5

        predicted_positions = []

        for monster, m_pos in monsters:
            predicted_position = (m_pos[0] + monster.dx, m_pos[1] + monster.dy)
            predicted_positions.append(predicted_position)


        legal_moves = self.get_legal_moves(wrld, b_pos) + [(0, 0)]

        safe_moves = []
        safest_move = (0, 0)
        safest_distance = -1

        for move in legal_moves:
            next_b = (b_pos[0] + move[0], b_pos[1] + move[1])

            nearest_distance = float("inf")

            for p_pos in predicted_positions:
                distance = self.monster_distance(next_b, p_pos)

                if distance < nearest_distance:
                    nearest_distance = distance

            if nearest_distance > 1:
                safe_moves.append(move)

            if nearest_distance > safest_distance:
                safest_distance = nearest_distance
                safest_move = move

        if chosen_move in safe_moves:
            return chosen_move

        if safe_moves:
            best_move = safe_moves[0]
            best_exit_distance = float("inf")

            for move in safe_moves:
                next_b = (b_pos[0] + move[0], b_pos[1] + move[1])
                exit_distance = self.distance(next_b, exit_pos)

                if exit_distance < best_exit_distance:
                    best_exit_distance = exit_distance
                    best_move = move

            return best_move

        return safest_move


    # RUNNING


    def do(self, wrld):

        b_pos = (self.x, self.y)
        m_pos = None
        monsters = self.find_monster(wrld)
        exit_pos = self.find_exit(wrld)

        if exit_pos is None:
            self.move(0,0)
            return
        
        chosen_move = (0,0)
        self.state = self.STATE_NAVIGATE

        if monsters:
            closest_monster = None
            closest_position = None
            closest_distance = float("inf")

            for canditate, position in monsters:
                distance = self.monster_distance(b_pos, position)

                if distance < closest_distance:
                    closest_monster = canditate
                    closest_position = position
                    closest_distance = distance

            monster = closest_monster
            m_pos = closest_position

            self.monster_direction = (monster.dx, monster.dy)

            predicted_m_pos = (m_pos[0] + monster.dx, m_pos[1] + monster.dy)

            self.monster_type = ("stupid" if monster.name == "stupid" else "aggressive"
    )

        # State machine logic

        if m_pos is not None and self.monster_distance(b_pos, m_pos) <= self.danger_radius:
            if self.monster_type == "stupid":
                self.state = self.STATE_RUN_AWAY_STUPID
            else:
                self.state = self.STATE_RUN_AWAY_SMART
        else:
            self.state = self.STATE_NAVIGATE

        if self.state == self.STATE_RUN_AWAY_STUPID:
            chosen_move = self.expectimax(wrld, b_pos, m_pos, exit_pos)

        elif self.state == self.STATE_RUN_AWAY_SMART:
            chosen_move = self.minimax(wrld, b_pos, predicted_m_pos, exit_pos)

        else:
            path = self.astar_search(wrld, b_pos, exit_pos)

            if path:
                next_step = path[0]
                chosen_move = (next_step[0] - self.x, next_step[1] - self.y)

        if monsters:
            chosen_move = self.check_move_multiple_monsters(wrld, b_pos, chosen_move, monsters, exit_pos)

        self.move(chosen_move[0], chosen_move[1])

#sys.path.insert(1, '../teamNN')
#from testcharacter import TestCharacter

##########################################################

# Create the game
# random.seed(123) # TODO Change this if you want different random choices
g = Game.fromfile('map.txt', sprite_dir='../../Bomberman/sprites/')
g.add_monster(StupidMonster("stupid", # name
                            "S",      # avatar
                            3, 5,     # position
))
g.add_monster(SelfPreservingMonster("aggressive", # name
                                    "A",          # avatar
                                    3, 13,        # position
                                    1             # detection range
))

# TODO Add your character
g.add_character(StateMachine("that fcking syd miller", # name
                              "C",  # avatar
                              0, 0,  # position
                              monster_type="aggressive", # IMPORTANT !!!! 
                                                     # Choose stupid, smart, aggressive
                              danger_radius= 4,
                              depth_limit=3
))

# Run!
g.go(50)
