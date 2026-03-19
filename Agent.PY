import heapq
import copy

# ─────────────────────────────────────────
#  Problem Definition
# ─────────────────────────────────────────

START = [
    [1, 2, 5],
    [3, 4, 0],
    [6, 7, 8]
]

GOAL = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 0]
]

# ─────────────────────────────────────────
#  Helper: Print Board
# ─────────────────────────────────────────

def print_board(board):
    """Display the 3x3 puzzle board."""
    print("┌───┬───┬───┐")
    for i, row in enumerate(board):
        cells = " │ ".join(str(x) if x != 0 else " " for x in row)
        print(f"│ {cells} │")
        if i < 2:
            print("├───┼───┼───┤")
    print("└───┴───┴───┘")


# ─────────────────────────────────────────
#  Heuristic Function — Manhattan Distance
# ─────────────────────────────────────────

def manhattan_distance(board, goal):
    """
    h(n) = sum of Manhattan distances of each tile from its goal position.
    Admissible: never overestimates actual moves needed.
    """
    # Pre-compute goal positions for each tile value
    goal_pos = {}
    for i in range(3):
        for j in range(3):
            goal_pos[goal[i][j]] = (i, j)

    distance = 0
    for i in range(3):
        for j in range(3):
            tile = board[i][j]
            if tile != 0:                      # blank tile is not counted
                gr, gc = goal_pos[tile]
                distance += abs(i - gr) + abs(j - gc)
    return distance


# ─────────────────────────────────────────
#  Successor Generation
# ─────────────────────────────────────────

def get_successors(board):
    """
    Generate all valid successor states by sliding the blank tile (0)
    in the four cardinal directions: Up, Down, Left, Right.
    Returns a list of (new_board, move_direction) tuples.
    """
    successors = []

    # Locate the blank tile
    blank_row, blank_col = None, None
    for i in range(3):
        for j in range(3):
            if board[i][j] == 0:
                blank_row, blank_col = i, j

    # (row_delta, col_delta, label)
    moves = [
        (-1,  0, "Up"),
        ( 1,  0, "Down"),
        ( 0, -1, "Left"),
        ( 0,  1, "Right"),
    ]

    for dr, dc, direction in moves:
        nr, nc = blank_row + dr, blank_col + dc
        if 0 <= nr < 3 and 0 <= nc < 3:          # bounds check
            new_board = copy.deepcopy(board)
            # Swap blank with target tile
            new_board[blank_row][blank_col], new_board[nr][nc] = \
                new_board[nr][nc], new_board[blank_row][blank_col]
            successors.append((new_board, direction))

    return successors


# ─────────────────────────────────────────
#  A* Search
# ─────────────────────────────────────────

def astar(start, goal):
    """
    Goal-Based Intelligent Agent — A* Search.

    Evaluation function:  f(n) = g(n) + h(n)
        g(n) — actual cost (moves taken so far)
        h(n) — Manhattan Distance heuristic to goal
        f(n) — estimated total cost through node n

    Uses a min-heap (priority queue) ordered by f(n).
    Guarantees optimal solution when h is admissible.

    Returns:
        path  — list of move strings (e.g. ["Down", "Right", ...])
        cost  — total number of moves (g at goal)
        nodes — total nodes expanded during search
    """
    h0 = manhattan_distance(start, goal)

    # Heap entry: (f, g, board, path)
    # board is stored as a tuple-of-tuples for hashability
    start_tuple = tuple(tuple(r) for r in start)
    heap = [(h0, 0, start_tuple, [])]

    visited = set()
    nodes_expanded = 0

    while heap:
        f, g, board_tuple, path = heapq.heappop(heap)

        if board_tuple in visited:
            continue

        visited.add(board_tuple)
        nodes_expanded += 1

        board = [list(row) for row in board_tuple]  # back to list for processing

        # ── Goal test ──────────────────────────────
        if board == goal:
            return path, g, nodes_expanded

        # ── Expand successors ──────────────────────
        for new_board, move in get_successors(board):
            new_tuple = tuple(tuple(r) for r in new_board)
            if new_tuple not in visited:
                new_g = g + 1
                new_h = manhattan_distance(new_board, goal)
                new_f = new_g + new_h               # f(n) = g(n) + h(n)
                heapq.heappush(heap, (new_f, new_g, new_tuple, path + [move]))

    return None, -1, nodes_expanded    # no solution exists


# ─────────────────────────────────────────
#  Apply Move (for step-by-step replay)
# ─────────────────────────────────────────

def apply_move(board, direction):
    """Apply a single move to a board and return the resulting board."""
    board = copy.deepcopy(board)
    for i in range(3):
        for j in range(3):
            if board[i][j] == 0:
                br, bc = i, j

    delta = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
    dr, dc = delta[direction]
    nr, nc = br + dr, bc + dc
    board[br][bc], board[nr][nc] = board[nr][nc], board[br][bc]
    return board


# ─────────────────────────────────────────
#  Main — Run & Display Solution
# ─────────────────────────────────────────

def main():
    print("=" * 45)
    print("  8-Puzzle Solver — Goal-Based A* Agent")
    print("=" * 45)

    print("\n Initial State:")
    print_board(START)

    print("\n Goal State:")
    print_board(GOAL)

    print("\n Searching with A*...\n")
    path, cost, nodes_expanded = astar(START, GOAL)

    if path is None:
        print("No solution found for this configuration.")
        return

    # ── Replay and display every step ──────────
    print("=" * 45)
    print(f"  Solution found in {cost} moves!")
    print(f"  Nodes expanded: {nodes_expanded}")
    print("=" * 45)

    board = copy.deepcopy(START)

    print("\n  Step 0 — Initial State")
    print_board(board)

    for step, move in enumerate(path, start=1):
        board = apply_move(board, move)
        print(f"\n  Step {step} — Move blank tile: {move}")
        print_board(board)

    print("\n" + "=" * 45)
    print(f"  Total Moves (Cost g):  {cost}")
    print(f"  Total Nodes Expanded:  {nodes_expanded}")
    print(f"  Solution Path:  {' → '.join(path)}")
    print("=" * 45)

    # ── Heuristic analysis at start ────────────
    h_start = manhattan_distance(START, GOAL)
    print(f"\n  Heuristic h(start) = {h_start}  (Manhattan Distance)")
    print(f"  Optimal cost  g    = {cost}")
    print(f"  h is admissible    = {h_start <= cost}  (h ≤ actual cost)")
    print("=" * 45)


if __name__ == "__main__":
    main()
