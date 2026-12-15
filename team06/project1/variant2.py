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

class StateMachine(CharacterEntity):

    # Navigate with A*, switch to expectimax when 
    # monster encounter occurs

    STATE_NAVIGATE = "Navigate" # uses a*
    STATE_RUN_AWAY = "Run_Away" # uses expectimax

    def __init__(self, name, avatar, x, y, danger_radius=3, depth_limit=2):
        super().__init__(name, avatar, x, y)
        self.state = self.STATE_NAVIGATE
        self.danger_radius = danger_radius
        self.depth_limit = depth_limit

    # setup

    def distance(self, p1, p2):
        """g(n) / manhattan distance"""
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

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
                if wrld.monsters_at(x, y):
                    return (x,y)
        return None

    def get_legal_moves(self, wrld, pos):
        """Returns N,S,E,W moves"""

        x, y = pos
        moves = [(0,1), (0,-1), (1,0), (-1,0), (0,0)] #CHecking N,S,E,W,none
        legal = []

        for dx, dy in moves:
            nx, ny = x + dx, y + dy

            if 0 <= nx < wrld.width() and 0 <= ny < wrld.height():
                if not wrld.wall_at(nx, ny):
                    legal.append((dx, dy))

        return legal

    ####################################################
    # STATE 1: NAVIGATION W/ A* (pasted from variant 1)#
    ####################################################

    # def heuristic(self, a, b): -> not needed for this..?
    #     """Heuristic for A*"""

    #     return abs(a[0] - b[0]) + abs(a[1] - b[1])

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

        # Records cheapest known route and how each cell was reached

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

    ####################################################
    #          STATE 2: NAVIGATION W/ Expectimax       #
    ####################################################

    def run_away_state(self, wrld, b_pos, m_pos, exit_pos):
        """Reward system for expectimax. Score for reaching exit is good,
        going towards monster cell is bad, Favors distance from the monster"""

        if b_pos == exit_pos:
            return 1000

        distance_to_monster = self.distance(b_pos, m_pos)
        if distance_to_monster == 0:
            return -1000

        score = (distance_to_monster * 100) - self.distance(b_pos, exit_pos)

        return score

    def max_value(self, wrld, b_pos, m_pos, exit_pos, depth):
        """Picks the best outcome among the possible moves"""

        if depth >= self.depth_limit or b_pos == exit_pos or b_pos == m_pos:
            return self.run_away_state(wrld, b_pos, m_pos, exit_pos)

        v = float('-inf')
        moves = self.get_legal_moves(wrld, b_pos)

        for dx, dy in moves:
            next_b_pos = (b_pos[0] + dx, b_pos[1] + dy)

            v = max(v, self.expected_value(wrld, next_b_pos, m_pos, exit_pos, depth + 1))

        return v

    def expected_value(self, wrld, b_pos, m_pos, exit_pos, depth):
        """Average the outcomes of monster moves""" # <- he did the monster mash

        if b_pos == exit_pos or b_pos == m_pos:
            return self.run_away_state(wrld, b_pos, m_pos, exit_pos)

        # Four direction monster moves
        monster_moves = [move for move in self.get_legal_moves(wrld, m_pos) if move != (0,0)]
        if not monster_moves:
            return self.max_value(wrld, b_pos, m_pos, exit_pos, depth)

        v = 0
        probability = 1 / len(monster_moves)

        for dx, dy in monster_moves:
            next_monster_pos = (m_pos[0] + dx, m_pos[1] + dy)
            v += probability * self.max_value(wrld, b_pos, next_monster_pos, exit_pos, depth)
        return v

    def expectimax(self, wrld, b_pos, m_pos, exit_pos): 
        """Select first move with the highest score"""
        best_action = (0,0)
        best_value = float ('-inf')

        for dx, dy in self.get_legal_moves(wrld, b_pos):
            next_b_pos = (b_pos[0] + dx, b_pos[1] + dy)
            value = self.expected_value(wrld, next_b_pos, m_pos, exit_pos, depth=1)
            if value > best_value:
                best_value = value
                best_action = (dx, dy)

        return best_action

    def do(self, wrld):
        """Chooses navigation or running away"""


        self.move(0,0) # stop last movement command

        b_pos = (self.x, self.y)
        m_pos = self.find_monster(wrld)
        exit_pos = self.find_exit(wrld)

        # State machine logic - uses expectimax when the monster is nearby

        if m_pos and self.distance(b_pos, m_pos) <= self.danger_radius:
            self.state = self.STATE_RUN_AWAY
        else:
            self.state = self.STATE_NAVIGATE

        if self.state == self.STATE_RUN_AWAY and m_pos:
            dx, dy = self.expectimax(wrld, b_pos, m_pos, exit_pos)
            self.move(dx,dy)
        else:
            if exit_pos:
                path = self.astar_search(wrld, b_pos, exit_pos)
                if path:
                    next_step = path[0]
                    self.move(next_step[0] - self.x, next_step[1] - self.y)

#sys.path.insert(1, '../teamNN')
#from testcharacter import TestCharacter

# Create the game
#random.seed(123) # TODO Change this if you want different random choices
g = Game.fromfile('map.txt', sprite_dir='../../Bomberman/sprites/')
g.add_monster(StupidMonster("stupid", # name
                            "S",      # avatar
                            3, 9      # position
))

# TODO Add your character
g.add_character(StateMachine("Team06", # name
                              "C",  # avatar
                              0, 0,  # position
                              depth_limit=3
))

# Run!
g.go(1)
