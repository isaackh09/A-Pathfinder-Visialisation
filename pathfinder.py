import heapq
import math
import random
import sys
import pygame
import time

# Settings
WIDTH, HEIGHT = 600, 600
ROWS, COLS = 100, 100
CELL_SIZE = WIDTH // COLS

# Perlin noise settings
NOISE_SCALE = 0.08      # Smaller = larger wall clusters, larger = finer patches
WALL_THRESHOLD = 0.56   # Higher = fewer walls, lower = denser walls

# Colors (R, G, B)
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)
BLACK = (30, 30, 30)
RED = (220, 50, 50)     # Target
BLUE = (50, 120, 235)   # Robot
GREEN = (50, 190, 90)   # Path

# Initialize Pygame
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pathfinding Grid - Click 1: Target, Click 2: Robot, Space: Path")
clock = pygame.time.Clock()


def fade(t):
    # Smoothstep curve: 6t^5 - 15t^4 + 10t^3
    return t * t * t * (t * (t * 6 - 15) + 10)


def lerp(a, b, t):
    return a + t * (b - a)


def build_permutation(seed):
    rng = random.Random(seed)
    p = list(range(256))
    rng.shuffle(p)
    return p + p


def grad(hash_val, x, y):
    h_val = hash_val & 7
    u = x if h_val < 4 else y
    v = y if h_val < 4 else x
    return (u if (h_val & 1) == 0 else -u) + (v if (h_val & 2) == 0 else -v)


def perlin_2d(x, y, perm):
    xi = math.floor(x) & 255
    yi = math.floor(y) & 255

    xf = x - math.floor(x)
    yf = y - math.floor(y)

    u = fade(xf)
    v = fade(yf)

    aa = perm[perm[xi] + yi]
    ab = perm[perm[xi] + yi + 1]
    ba = perm[perm[xi + 1] + yi]
    bb = perm[perm[xi + 1] + yi + 1]

    x1 = lerp(grad(aa, xf, yf), grad(ba, xf - 1, yf), u)
    x2 = lerp(grad(ab, xf, yf - 1), grad(bb, xf - 1, yf - 1), u)
    return lerp(x1, x2, v)


def generate_perlin_grid(rows, cols, scale=NOISE_SCALE, threshold=WALL_THRESHOLD, seed=None):
    if seed is None:
        seed = random.randrange(1_000_000_000)
    perm = build_permutation(seed)

    raw_values = [[0.0 for _ in range(cols)] for _ in range(rows)]
    min_val = float("inf")
    max_val = float("-inf")

    for r in range(rows):
        for c in range(cols):
            val = perlin_2d(c * scale, r * scale, perm)
            raw_values[r][c] = val
            if val < min_val:
                min_val = val
            if val > max_val:
                max_val = val

    span = max_val - min_val
    new_grid = [[0 for _ in range(cols)] for _ in range(rows)]

    for r in range(rows):
        for c in range(cols):
            norm = (raw_values[r][c] - min_val) / span if span > 1e-9 else 0.5
            new_grid[r][c] = 1 if norm >= threshold else 0

    return new_grid


grid = generate_perlin_grid(ROWS, COLS)
target_pos = None  # (row, col)
robot_pos = None   # (row, col)
path = []          # List of (row, col) cells


def draw_grid():
    global robot_pos
    screen.fill(WHITE)

    # Draw walls
    for row in range(ROWS):
        for col in range(COLS):
            rect = (col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            if grid[row][col] == 1:
                pygame.draw.rect(screen, BLACK, rect)

    if robot_pos is not None:
        for r, c in path:
            pygame.draw.rect(screen, GREEN, (c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw target (red)
    if target_pos is not None:
        tr, tc = target_pos
        pygame.draw.rect(screen, RED, (tc * CELL_SIZE, tr * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw robot (blue)
    if robot_pos is not None:
        rr, rc = robot_pos
        pygame.draw.rect(screen, BLUE, (rc * CELL_SIZE, rr * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw grid lines when cells are large enough to see them clearly
    if CELL_SIZE >= 4:
        for x in range(0, WIDTH, CELL_SIZE):
            pygame.draw.line(screen, GRAY, (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, CELL_SIZE):
            pygame.draw.line(screen, GRAY, (0, y), (WIDTH, y))


def h(ax, ay, bx, by):
    dx = abs(ax - bx)
    dy = abs(ay - by)
    return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)


def reconstruct_path(moves, current):
    reconstructed = [current]
    while current in moves:
        current = moves[current]
        reconstructed.append(current)
    reconstructed.reverse()
    return reconstructed


def astar(grid, start, goal):
    if start is None or goal is None:
        return []

    rows = len(grid)
    cols = len(grid[0])
    rx, ry = start
    gx, gy = goal

    if not (0 <= rx < rows and 0 <= ry < cols and 0 <= gx < rows and 0 <= gy < cols):
        return []
    if grid[rx][ry] == 1 or grid[gx][gy] == 1:
        return []

    dist = h(rx, ry, gx, gy)
    moves = {}
    g_score = {start: 0}
    open_heap = [(dist, (rx, ry))]
    closed = set()

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in closed:
            continue

        if current == goal:
            return reconstruct_path(moves, current)

        closed.add(current)
        cx, cy = current

        for x, y in ((0, 1), (1, 0), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            cost = math.sqrt(2) if (abs(x) + abs(y) > 1) else 1

            nr, nc = cx + x, cy + y
            if not (0 <= nr < rows and 0 <= nc < cols) or grid[nr][nc] == 1:
                continue

            if x != 0 and y != 0:
                if grid[cx + x][cy] == 1 or grid[cx][cy + y] == 1:
                    continue

            candidate = (nr, nc)
            tentative_g = cost + g_score[current]

            if tentative_g < g_score.get(candidate, float("inf")):
                g_score[candidate] = tentative_g
                moves[candidate] = current
                f_score = tentative_g + h(nr, nc, gx, gy)
                heapq.heappush(open_heap, (f_score, candidate))

    return []


def main():
    global grid, target_pos, robot_pos, path
    move_timer = 0
    delay = 0.1

    running = True
    while running:
        dt = clock.tick(60) / 1000
        move_timer += dt
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            # Press R to generate a new Perlin noise map and clear everything else
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                grid = generate_perlin_grid(ROWS, COLS)
                target_pos = None
                robot_pos = None
                path = []

            # Press C to clear target, robot, and path
            if event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                target_pos = None
                robot_pos = None
                path = []

            # Press SPACE to compute path when both robot and target are set
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
               if robot_pos is not None and target_pos is not None:
                   path = astar(grid, robot_pos, target_pos)
                   if len(path) > 1:
                       path.pop(0)  # Already at starting cell
                   move_timer = 0.0
               else:
                   path = []

            # Left click: 1st click = target, 2nd click = robot, 3rd click = new target
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mouse_x, mouse_y = pygame.mouse.get_pos()
                col = mouse_x // CELL_SIZE
                row = mouse_y // CELL_SIZE
                if 0 <= row < ROWS and 0 <= col < COLS:
                    clicked = (row, col)
                    grid[row][col] = 0  # Ensure the cell is walkable

                    if target_pos is None or robot_pos is not None:
                        target_pos = clicked
                        robot_pos = None
                        path = []
                    elif clicked != target_pos:
                        robot_pos = clicked
                        path = []
        if len(path) > 0 and move_timer >= delay:
            move_timer = 0.0
            robot_pos = path.pop(0)

        draw_grid()
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()