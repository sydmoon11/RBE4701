# This is necessary to find the main code
import sys
sys.path.insert(0, '../../Bomberman') # <- capitalization issue
sys.path.insert(1, '..')

# Import necessary stuff
from game import Game
from entity import CharacterEntity
from queue import PriorityQueue

class astar(CharacterEntity):
    def __init__(self, name, avatar, x, y):
        super().__init__(name, avatar, x, y)

    def heuristic(self, a, b):
        """Heuristic for A*"""

        return abs(a[0] - b[0]) + abs(a[1] - b[1])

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

            for next in self.get_neighbors(wrld, current):
                new_cost = cost_so_far[current] + 1
                if next not in cost_so_far or new_cost < cost_so_far[next]:
                    cost_so_far[next] = new_cost
                    priority = new_cost + self.heuristic(goal, next)
                    frontier.put((priority, next))
                    came_from[next] = current

        if goal not in came_from:
            return []

        path = []
        curr = goal
        while curr != start:
            path.append(curr)
            curr = came_from[curr]
        path.reverse()

        return path

    def find_exit(self, wrld):

        for x in range(wrld.width()):
            for y in range(wrld.height()):
                if wrld.exit_at(x, y):
                    return (x,y)
        return None

    def do(self, wrld):

        start = (self.x, self.y)
        goal = self.find_exit(wrld)

        if goal is None:
            return

        path = self.astar_search(wrld, start, goal)

        if path:
            next_step = path[0]
            dx = next_step[0] - self.x
            dy = next_step[1] - self.y
            self.move(dx, dy)
        
# sys.path.insert(1, '../teamNN')

# Uncomment this if you want the empty test character
#from testcharacter import TestCharacter

# Uncomment this if you want the interactive character
from interactivecharacter import InteractiveCharacter

# Create the game
g = Game.fromfile('map.txt', sprite_dir='../../Bomberman/sprites/')

# TODO Add your character

# Uncomment this if you want the test character
# g.add_character(TestCharacter("me", # name
#                               "C",  # avatar
#                               0, 0  # position
# ))

# Uncomment this if you want the interactive character
g.add_character(astar("me", # name
                                     "C",  # avatar
                                     0, 0  # position
))

# Run!

# Use this if you want to press ENTER to continue at each step
# g.go(0)

# Use this if you want to proceed automatically
g.go(100)
