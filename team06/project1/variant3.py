# This is necessary to find the main code
import sys
sys.path.insert(0, '../../Bomberman') # <- capitalization issue
sys.path.insert(1, '..')

# Import necessary stuff
import random
from queue import PriorityQueue
from game import Game
from entity import CharacterEntity
from monsters.stupid_monster import StupidMonster
from monsters.selfpreserving_monster import SelfPreservingMonster

class StateMachine(CharacterEntity):
    
    STATE_NAVIGATE = "Navigate" # uses a*
    STATE_RUN_AWAY_STUPID = "Run_Away_Stupid" # uses expectimax
    STATE_RUN_AWAY_SMART = "Run_Away_Smart" # uses minimax / alpha/beta pruing

    def __init__(self, name, avatar, x, y, monster_type, danger_radius=3, depth_limit=2):
        super().__init__(name, avatar, x, y)
        self.state = self.STATE_NAVIGATE
        self.monster_type = monster_type
        self.danger_radius = danger_radius
        self.depth_limit = depth_limit
        

    # Setup functions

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

    def find_monster(self, wrld):
        """Locate Monster"""
        for x in range(wrld.width()):
            for y in range(wrld.height()):
                monsters = wrld.monsters_at(x,y)

                if monsters:
                    return monsters[0], (x,y)
                
        return None, None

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
        """Cut off search for minimax, Scores positions"""
        if b_pos == exit_pos:
            return 100000

        # Cells where the monster is are dangerous -> worse score
        distance_monster = self.monster_distance(b_pos, m_pos)
        if distance_monster <= 1:
            return -100000
        if distance_monster == 2:
            return -5000

        # favor safety
        return (distance_monster * 100) - self.distance(b_pos, exit_pos) * 10

    ####################################################
    # STATE 1: NAVIGATION W/ A*                        #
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
    # STATE 2: NAVIGATION W/ Expectimax (for stupid monster) #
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
        """Return best score among character's modeled moves"""

        if depth >= self.depth_limit or b_pos == exit_pos or b_pos == m_pos:
            return self.run_away_state(wrld, b_pos, m_pos, exit_pos)

        v = float('-inf')
        moves = self.get_legal_moves(wrld, b_pos)

        for dx, dy in moves:
            next_b_pos = (b_pos[0] + dx, b_pos[1] + dy)

            v = max(v, self.expected_value(wrld, next_b_pos, m_pos, exit_pos, depth + 1))

        return v

    def expected_value(self, wrld, b_pos, m_pos, exit_pos, depth):
        """Avg score across modeled monster moves"""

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
        """Choose character move with the highest expected score"""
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
    # STATE 3: NAVIGATION W/ Minimax a/b pruning       #
    ####################################################

    def minimax_max(self, wrld, b_pos, m_pos, exit_pos, depth, alpha, beta):
        """Evaluate our best move with a/b pruning"""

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
        """Pick character with best worst case score"""

        if b_pos == exit_pos or self.monster_distance(b_pos, m_pos) <= 1:
            return self.eval_board(b_pos, m_pos, exit_pos)

        v = float ('inf')
        moves = self.get_monster_moves(wrld, m_pos)
        if not moves:
            return self.eval_board(b_pos, m_pos, exit_pos)

        # Perfer moves that leave more than one distance away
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

        best_action = (0,0)
        best_v = float('-inf')
        alpha = float('-inf')
        beta = float('inf')

        for dx, dy in legal_moves:
            next_b = (b_pos[0] + dx, b_pos[1] + dy)
            v = self.minimax_min(wrld, next_b, m_pos, exit_pos, depth=1, alpha=alpha, beta=beta)
            if v > best_v:
                best_v = v
                best_action = (dx, dy)
            alpha = max(alpha, best_v)
            
        return best_action

    # RUNNING


    def do(self, wrld):
        """Switches between A* and run away states"""

        b_pos = (self.x, self.y)
        monster, m_pos = self.find_monster(wrld)
        exit_pos = self.find_exit(wrld)

        # Sensed monster contains the direction it selected this turn

        predicted_m_pos = m_pos

        if monster is not None:
            predicted_m_pos = (m_pos[0] + monster.dx, m_pos[1] + monster.dy)

        # State machine logic

        if m_pos is not None and self.monster_distance(b_pos, m_pos) <= self.danger_radius:
            if self.monster_type == "stupid":
                self.state = self.STATE_RUN_AWAY_STUPID
            else:
                self.state = self.STATE_RUN_AWAY_SMART
        else:
            self.state = self.STATE_NAVIGATE

        if self.state == self.STATE_RUN_AWAY_STUPID:
            dx, dy = self.expectimax(wrld, b_pos, m_pos, exit_pos)
            self.move(dx,dy)
        elif self.state == self.STATE_RUN_AWAY_SMART:
            dx, dy = self.minimax(wrld, b_pos, predicted_m_pos, exit_pos)
            self.move(dx,dy)
        else:
            if exit_pos:
                path = self.astar_search(wrld, b_pos, exit_pos)
                if path:
                    next_step = path[0]
                    self.move(next_step[0] - self.x, next_step[1] - self.y)

#sys.path.insert(1, '../teamNN')
#from testcharacter import TestCharacter

# # Create the game
g = Game.fromfile('map.txt', sprite_dir='../../Bomberman/sprites/')
g.add_monster(SelfPreservingMonster("self_preserving", # name
                                    "S",              # avatar
                                    3, 9,             # position
                                    1                 # detection range
))

# g = Game.fromfile('map.txt', sprite_dir='../../Bomberman/sprites/')
# g.add_monster(StupidMonster("stupid", # name
#                             "S",      # avatar
#                             3, 9      # position
# ))

# TODO Add your character
g.add_character(StateMachine("Team06", # name
                              "C",  # avatar
                              0, 0,  # position
                              monster_type="smart", # IMPORTANT !!!! 
                                                     # Choose stupid, smart, aggressive
                              depth_limit=3
))

# Run!
g.go(100)
