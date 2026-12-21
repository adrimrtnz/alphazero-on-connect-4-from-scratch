"""
AlphaZero on Connect-4 from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_empty_board
import numpy as np

def make_empty_board():
    """Return a 6x7 integer numpy array of zeros representing an empty Connect-4 board."""
    return np.zeros(shape=(6, 7), dtype=np.int32)

# Step 2 - column_top_row
def column_top_row(board, column):
    """Return the lowest empty row in `column`, or -1 if the column is full."""
    # scan the column from the bottom up and return the first empty row index
    col = board[:, column]
    for i in range(len(col) - 1, -1, -1):
        if col[i] == 0:
            return i
    return -1

# Step 3 - drop_piece
def drop_piece(board, column, player):
    # place `player` in the lowest empty row of `column` and return the new board
    new_board = board.copy()
    row = column_top_row(board=board, column=column)
    if row == -1:
        raise ValueError
    new_board[row, column] = player
    return new_board

# Step 4 - column_full
import numpy as np

def column_full(board, column):
    """Return True if `column` has no empty rows left."""
    return column_top_row(board=board, column=column) == -1

# Step 5 - valid_moves
def valid_moves(board):
    # return a list of column indices that still have at least one empty row
    return [
        i for i in range(board.shape[-1]) if not column_full(board=board, column=i)
    ]

# Step 6 - four_in_a_row_horizontal
def four_in_a_row_horizontal(board):
    for row in board:
        for i in range(0, board.shape[1] - 3):
            for player in {1, 2}:
                if (row[i:i+4] == player).sum() == 4:
                    return player
    return 0

# Step 7 - four_in_a_row_vertical
def four_in_a_row_vertical(board):
    # scan every column for four consecutive matching non-zero pieces vertically
    for row in board.T:
        for i in range(0, board.shape[1] - 3):
            for player in {1, 2}:
                if (row[i:i+4] == player).sum() == 4:
                    return player
    return 0

# Step 8 - four_in_a_row_diagonal_down_right
def four_in_a_row_diagonal_down_right(board):
    # scan every down-right diagonal of the 6x7 board for four matching non-zero pieces
    n_diags = board.shape[0] // 2
    for k in range(-n_diags, n_diags + 1):
        diag = np.diag(board, k=k)
        for i in range(0, diag.shape[0] - 3):
            for player in { 1, 2 }:
                if (diag[i:i+4] == player).sum() >= 4:
                    return player
    return 0

# Step 9 - four_in_a_row_diagonal_up_right
def four_in_a_row_diagonal_up_right(board):
    # scan every up-right diagonal for four consecutive matching non-zero pieces
    antiboard = np.fliplr(board)
    n_diags = antiboard.shape[0] // 2
    for k in range(-n_diags, n_diags + 1):
        diag = np.diag(antiboard, k=k)
        for i in range(0, diag.shape[0] - 3):
            for player in { 1, 2 }:
                if (diag[i:i+4] == player).sum() >= 4:
                    return player
    return 0

# Step 10 - check_winner
import numpy as np

def check_winner(board):
    """Return 1 or 2 if that player has four in a row, else 0."""
    # combine the four direction scans and return the first non-zero result

    checks = [
        four_in_a_row_horizontal,
        four_in_a_row_vertical,
        four_in_a_row_diagonal_down_right,
        four_in_a_row_diagonal_up_right,
    ]
    
    for check in checks:
        if (winner := check(board)):
            return winner
    return 0

# Step 11 - board_is_full
def board_is_full(board):
    # return True when no column has an empty slot left
    return np.all((board[0] != 0)).item() or len(valid_moves(board)) == 0

# Step 12 - is_terminal
def is_terminal(board):
    # return (done, winner) using check_winner and board_is_full.
    winner = check_winner(board)
    done = (winner != 0) or board_is_full(board)
    return (done, winner)

# Step 13 - other_player
def other_player(player):
    return 1 if player > 1 else 2

# Step 14 - step_env
def step_env(board, column, player):
    # drop piece for player, then return (new_board, done, winner, next_player).
    new_board = drop_piece(board, column, player)
    done, winner = is_terminal(new_board)
    next_player = other_player(player)
    return (new_board, done, winner, next_player)

# Step 15 - encode_board
def encode_board(board, current_player):
    """Encode a 6x7 board as a (2, 6, 7) float32 tensor from current_player's view."""
    # build two binary planes (current player, opponent) and stack them
    c_player_b = (board == current_player).astype(np.float32)
    o_player_b = (board == other_player(current_player)).astype(np.float32)
    return np.stack([c_player_b, o_player_b], axis=0)

# Step 16 - board_to_torch_tensor
def board_to_torch_tensor(board, current_player):
    # encode the board and return it as a float32 torch tensor of shape (1, 2, 6, 7).
    return torch.from_numpy(encode_board(board, current_player)).unsqueeze(dim=0)

# Step 17 - init_conv_backbone
def init_conv_backbone(in_channels=2, hidden_channels=16):
    # Build a small convolutional backbone preserving the 6x7 spatial shape.
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=in_channels, out_channels=hidden_channels, kernel_size=3, padding=1),
        nn.ReLU(),
    )

# Step 18 - init_policy_head
import torch
import torch.nn as nn

def init_policy_head(hidden_channels=16, num_columns=7):
    """Return an nn.Module mapping (B, hidden_channels, 6, 7) -> (B, num_columns) logits."""
    # build a small policy head that projects backbone features to column logits
    out_channels = hidden_channels // 4
    in_features = out_channels * 6 * 7
    return nn.Sequential(
        nn.Conv2d(in_channels=hidden_channels, out_channels=out_channels, kernel_size=1, padding=0),
        nn.Flatten(start_dim=1, end_dim=-1),
        nn.Linear(in_features=in_features, out_features=num_columns),
    )

# Step 19 - init_value_head
import torch
import torch.nn as nn

def init_value_head(hidden_channels=16):
    """Return an nn.Module mapping (B, hidden_channels, 6, 7) -> (B, 1) in (-1, 1)."""
    # build a value head that collapses backbone features to a single bounded scalar per board.
    out_channels = hidden_channels // 4
    in_features = out_channels * 6 * 7
    return nn.Sequential(
        nn.Conv2d(in_channels=hidden_channels, out_channels=out_channels, kernel_size=1, padding=0),
        nn.Flatten(start_dim=1, end_dim=-1),
        nn.Linear(in_features=in_features, out_features=1),
        nn.Tanh(),  
    )

# Step 20 - build_policy_value_net
import torch
import torch.nn as nn

class PolicyValueNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_columns):
        super().__init__()
        self.backbone = init_conv_backbone(in_channels=in_channels, hidden_channels=hidden_channels)
        self.policy_head = init_policy_head(hidden_channels=hidden_channels, num_columns=num_columns)
        self.value_head = init_value_head(hidden_channels=hidden_channels)

    def forward(self, x):
        x = self.backbone(x)
        logits = self.policy_head(x)
        value = self.value_head(x)
        return logits, value

def build_policy_value_net(in_channels=2, hidden_channels=16, num_columns=7):
    """Compose backbone + policy head + value head into one nn.Module."""
    return PolicyValueNet(in_channels, hidden_channels, num_columns)

# Step 21 - policy_value_forward
import torch
import torch.nn as nn

def policy_value_forward(net, encoded_board):
    """Run encoded_board (B,2,6,7) through net and return (logits, value)."""
    return net.forward(encoded_board)

# Step 22 - action_mask
import numpy as np

def action_mask(board):
    # return a length-7 boolean mask, True where the column is legal
    a = np.arange(7)
    val_m = valid_moves(board)
    return np.isin(a, val_m)

# Step 23 - masked_policy_logits
import torch

def masked_policy_logits(logits, mask):
    """Set logits at illegal columns to -inf.

    logits: torch.Tensor of shape (..., 7)
    mask:   bool array/tensor of shape (7,), True = legal
    returns: torch.Tensor of same shape as logits
    """
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    return torch.where(mask, logits, float('-inf'))

# Step 24 - masked_log_softmax
import torch

def masked_log_softmax(logits, mask):
    """Log-softmax of logits with illegal columns (mask=False) forced to -inf."""
    # mask out illegal columns, then apply log-softmax over the last dim.
    z = masked_policy_logits(logits, mask)
    return torch.log_softmax(z, dim=-1)

# Step 25 - sample_action_from_policy
import torch

def sample_action_from_policy(logits, mask, temperature=1.0):
    """Sample a legal column from a tempered masked categorical policy."""
    scaled_logits = logits / temperature
    p_logits = masked_policy_logits(scaled_logits, mask)
    probs  = torch.softmax(p_logits, dim=-1)
    index  = torch.multinomial(probs, num_samples=1).int().item()
    return index

# Step 26 - greedy_action_from_policy
import torch

def greedy_action_from_policy(logits, mask):
    """Return the argmax legal column index from masked policy logits."""
    return torch.argmax(masked_policy_logits(logits, mask)).item()

# Step 27 - make_mcts_node
def make_mcts_node(prior=0.0, parent=None):
    # build a dict with prior, visit_count, value_sum, children, and parent fields.
    
    return {
        'prior': prior,
        'visit_count': 0,
        'value_sum': 0.0,
        'children': {},
        'parent': parent,
    }

# Step 28 - node_q_value
def node_q_value(node):
    # return the mean value Q = value_sum / visit_count, or 0.0 if visit_count == 0
    if node.get('visit_count') == 0:
        return 0 
    return node.get('value_sum', 0) / node.get('visit_count')

# Step 29 - ucb_score
import math

def ucb_score(parent, child, c_puct=1.5):
    # return Q(child) + c_puct * prior * sqrt(N_parent) / (1 + N_child)
    N_parent = parent.get('visit_count', 0)
    N_child = child.get('visit_count', 0)
    q_c = node_q_value(child) if N_child != 0 else 0
    frac = math.sqrt(N_parent) / (1 + N_child)

    return q_c + c_puct * child.get('prior', 0) * frac

# Step 30 - select_best_child
def select_best_child(node, legal_actions, c_puct=1.5):
    # return (action, child) maximizing PUCT among legal children of node.
    legal = set(legal_actions)
    candidates = [
        (action, child)
        for action, child in node.get('children', dict()).items()
        if action in legal
    ]
    best = max(candidates, key=lambda c: ucb_score(node, c[1], c_puct))
    return best

# Step 31 - select_leaf
def select_leaf(root, c_puct):
    # walk down the MCTS tree picking the best PUCT child until a non-expanded node is reached
    best = root
    while best.get('is_expanded', False):
        legal_a = list(best.get('children', dict()).keys())
        _, best = select_best_child(best, legal_actions=legal_a, c_puct=c_puct)  
    return best

# Step 32 - evaluate_with_network
def evaluate_with_network(net, state, to_play):
    # run net on encoded state and return (masked priors np.ndarray (7,), value float)
    with torch.no_grad():
        enc_board     = board_to_torch_tensor(state, to_play)
        logits, value = policy_value_forward(net, enc_board)
        mask   = action_mask(state)
        priors = masked_log_softmax(logits, mask).exp()
    return priors.squeeze(0).detach().cpu().numpy(), value.item()

# Step 33 - expand_node
def expand_node(node, priors):
    # attach a child node for every legal move with the corresponding network prior
    v_moves = valid_moves(node['board'])
    other = other_player(node['to_play'])
    
    for move in v_moves:
        child_board = drop_piece(node['board'], column=move, player=node['to_play'])
        child = make_mcts_node(prior=priors[move], parent=node)
        child['board'] = child_board
        child['to_play'] = other
        node['children'][move] = child

    node['is_expanded'] = True

# Step 34 - backup_value
def backup_value(leaf, value):
    # walk from leaf up through parents, updating visit_count and value_sum with alternating signs
    node = leaf
    current_value = -value
    node['visit_count'] += 1
    node['value_sum']    = node['value_sum'] + value

    while node['parent']:
        node['parent']['visit_count'] += 1
        node['parent']['value_sum']   += current_value
        node = node['parent']
        current_value = -current_value

# Step 35 - run_one_simulation
def run_one_simulation(root, net, c_puct):
    # run one MCTS simulation: select a leaf, evaluate, expand if non-terminal, backup.
    leaf = select_leaf(root, c_puct)
    done, winner = is_terminal(leaf.get('board'))

    if not done:
        priors, value = evaluate_with_network(
            net=net,
            state=leaf.get('board'),
            to_play=leaf.get('to_play')
            )
        expand_node(leaf, priors)
    else:
        value = 0 if winner == 0 else -1
        leaf['is_expanded'] = False
    backup_value(leaf, value)

# Step 36 - run_mcts
def run_mcts(state, to_play, net, num_simulations, c_puct):
    # build a fresh root for (state, to_play) and run num_simulations PUCT simulations
    root = make_mcts_node(prior=0.0, parent=None)
    root['board'] = state
    root['to_play'] = to_play

    for _ in range(num_simulations):
        run_one_simulation(root, net, c_puct)
    
    return root

# Step 37 - visit_count_policy
def visit_count_policy(root, temperature=1.0):
    # convert root child visit counts into a length-7 probability vector over columns
    visit_count = np.zeros(7)
    total = 0

    if not root.get('children', dict()):
        # fallback to uniform
        return np.ones(7) / 7

    for child_idx, child_data in root.get('children', dict()).items():
        visit_count[child_idx] = child_data.get('visit_count', 0)
    
    if temperature == 0.0:
        # collapse onto the single most-visited column
        best = np.argmax(visit_count)
        out = np.zeros(7)
        out[best] = 1.0
        return out
    
    visit_count = visit_count ** (1 / temperature)
    out = torch.tensor(visit_count / visit_count.sum())
    return torch.round(out, decimals=4)

# Step 38 - mcts_choose_action
def mcts_choose_action(state, to_play, net, num_simulations, c_puct, temperature=1.0):
    # Run MCTS at the given state and return (action, visit-count policy vector).
    root = run_mcts(state, to_play, net, num_simulations, c_puct)
    policy = visit_count_policy(root, temperature)
    mask = action_mask(state)
    action = sample_action_from_policy(torch.Tensor(policy), mask ,temperature)
    return action, policy

# Step 39 - record_self_play_step (not yet solved)
# TODO: implement

# Step 40 - play_self_play_game (not yet solved)
# TODO: implement

# Step 41 - assign_value_targets (not yet solved)
# TODO: implement

# Step 42 - generate_self_play_batch (not yet solved)
# TODO: implement

# Step 43 - value_loss_mse (not yet solved)
# TODO: implement

# Step 44 - policy_loss_cross_entropy (not yet solved)
# TODO: implement

# Step 45 - l2_regularization_loss (not yet solved)
# TODO: implement

# Step 46 - combined_loss (not yet solved)
# TODO: implement

# Step 47 - encode_batch_states (not yet solved)
# TODO: implement

# Step 48 - iterate_minibatches (not yet solved)
# TODO: implement

# Step 49 - training_step (not yet solved)
# TODO: implement

# Step 50 - training_epoch (not yet solved)
# TODO: implement

# Step 51 - self_play_iteration (not yet solved)
# TODO: implement

# Step 52 - train_loop (not yet solved)
# TODO: implement

# Step 53 - random_policy_action (not yet solved)
# TODO: implement

# Step 54 - greedy_agent_action (not yet solved)
# TODO: implement

# Step 55 - play_one_match (not yet solved)
# TODO: implement

# Step 56 - match_win_rate (not yet solved)
# TODO: implement

# Step 57 - evaluate_against_random (not yet solved)
# TODO: implement

