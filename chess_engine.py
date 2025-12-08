"""
Complete Chess Engine with Alpha-Beta Pruning
"""

import copy
from typing import List, Tuple, Optional, Dict
import time

class ChessEngine:
    """
    Complete chess engine with move generation, validation, and AI.
    Designed to be easily integrated with GUI or ML components.
    """
    
    # Piece representations
    EMPTY = 0
    W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING = 1, 2, 3, 4, 5, 6
    B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING = -1, -2, -3, -4, -5, -6
    
    # Piece value constants for evaluation
    PIECE_VALUES = {
        0: 0,
        1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 20000,
        -1: -100, -2: -320, -3: -330, -4: -500, -5: -900, -6: -20000
    }
    
    # Positional bonus tables (from white's perspective)
    PAWN_TABLE = [
        0,  0,  0,  0,  0,  0,  0,  0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5,  5, 10, 25, 25, 10,  5,  5,
        0,  0,  0, 20, 20,  0,  0,  0,
        5, -5,-10,  0,  0,-10, -5,  5,
        5, 10, 10,-20,-20, 10, 10,  5,
        0,  0,  0,  0,  0,  0,  0,  0
    ]
    
    KNIGHT_TABLE = [
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50
    ]
    
    BISHOP_TABLE = [
        -20,-10,-10,-10,-10,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5, 10, 10,  5,  0,-10,
        -10,  5,  5, 10, 10,  5,  5,-10,
        -10,  0, 10, 10, 10, 10,  0,-10,
        -10, 10, 10, 10, 10, 10, 10,-10,
        -10,  5,  0,  0,  0,  0,  5,-10,
        -20,-10,-10,-10,-10,-10,-10,-20
    ]
    
    ROOK_TABLE = [
        0,  0,  0,  0,  0,  0,  0,  0,
        5, 10, 10, 10, 10, 10, 10,  5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        0,  0,  0,  5,  5,  0,  0,  0
    ]
    
    QUEEN_TABLE = [
        -20,-10,-10, -5, -5,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5,  5,  5,  5,  0,-10,
        -5,  0,  5,  5,  5,  5,  0, -5,
        0,  0,  5,  5,  5,  5,  0, -5,
        -10,  5,  5,  5,  5,  5,  0,-10,
        -10,  0,  5,  0,  0,  0,  0,-10,
        -20,-10,-10, -5, -5,-10,-10,-20
    ]
    
    KING_MIDDLE_TABLE = [
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -20,-30,-30,-40,-40,-30,-30,-20,
        -10,-20,-20,-20,-20,-20,-20,-10,
        20, 20,  0,  0,  0,  0, 20, 20,
        20, 30, 10,  0,  0, 10, 30, 20
    ]
    
    def __init__(self):
        """Initialize a new chess game"""
        self.board = self._create_starting_position()
        self.white_to_move = True
        self.move_history = []
        self.castle_rights = {'wk': True, 'wq': True, 'bk': True, 'bq': True}
        self.en_passant_square = None
        self.halfmove_clock = 0
        self.fullmove_number = 1
        
        # For AI
        self.nodes_searched = 0
        self.transposition_table = {}
        
    def _create_starting_position(self) -> List[int]:
        """Create the standard chess starting position"""
        board = [0] * 64
        
        # Black pieces (rank 8 and 7)
        board[0] = self.B_ROOK
        board[1] = self.B_KNIGHT
        board[2] = self.B_BISHOP
        board[3] = self.B_QUEEN
        board[4] = self.B_KING
        board[5] = self.B_BISHOP
        board[6] = self.B_KNIGHT
        board[7] = self.B_ROOK
        for i in range(8, 16):
            board[i] = self.B_PAWN
            
        # White pieces (rank 2 and 1)
        for i in range(48, 56):
            board[i] = self.W_PAWN
        board[56] = self.W_ROOK
        board[57] = self.W_KNIGHT
        board[58] = self.W_BISHOP
        board[59] = self.W_QUEEN
        board[60] = self.W_KING
        board[61] = self.W_BISHOP
        board[62] = self.W_KNIGHT
        board[63] = self.W_ROOK
        
        return board
    
    def pos_to_index(self, row: int, col: int) -> int:
        """Convert (row, col) to board index"""
        return row * 8 + col
    
    def index_to_pos(self, index: int) -> Tuple[int, int]:
        """Convert board index to (row, col)"""
        return index // 8, index % 8
    
    def is_valid_square(self, row: int, col: int) -> bool:
        """Check if a square is on the board"""
        return 0 <= row < 8 and 0 <= col < 8
    
    def is_white_piece(self, piece: int) -> bool:
        """Check if a piece is white"""
        return piece > 0
    
    def is_black_piece(self, piece: int) -> bool:
        """Check if a piece is black"""
        return piece < 0
    
    def is_enemy_piece(self, piece: int, white_moving: bool) -> bool:
        """Check if a piece belongs to the opponent"""
        if white_moving:
            return self.is_black_piece(piece)
        return self.is_white_piece(piece)
    
    def is_own_piece(self, piece: int, white_moving: bool) -> bool:
        """Check if a piece belongs to the current player"""
        if white_moving:
            return self.is_white_piece(piece)
        return self.is_black_piece(piece)
    
    def generate_pawn_moves(self, pos: int, white_moving: bool) -> List[Tuple[int, int, Optional[int]]]:
        """Generate all legal pawn moves from a position"""
        moves = []
        row, col = self.index_to_pos(pos)
        direction = -1 if white_moving else 1
        start_row = 6 if white_moving else 1
        promotion_row = 0 if white_moving else 7
        
        # Forward move
        new_row = row + direction
        if self.is_valid_square(new_row, col):
            new_pos = self.pos_to_index(new_row, col)
            if self.board[new_pos] == self.EMPTY:
                if new_row == promotion_row:
                    # Promotion
                    for piece in [self.W_QUEEN, self.W_ROOK, self.W_BISHOP, self.W_KNIGHT]:
                        if not white_moving:
                            piece = -piece
                        moves.append((pos, new_pos, piece))
                else:
                    moves.append((pos, new_pos, None))
                
                # Double move from starting position
                if row == start_row:
                    new_row2 = row + 2 * direction
                    new_pos2 = self.pos_to_index(new_row2, col)
                    if self.board[new_pos2] == self.EMPTY:
                        moves.append((pos, new_pos2, None))
        
        # Captures
        for dc in [-1, 1]:
            new_col = col + dc
            if self.is_valid_square(new_row, new_col):
                new_pos = self.pos_to_index(new_row, new_col)
                if self.is_enemy_piece(self.board[new_pos], white_moving):
                    if new_row == promotion_row:
                        for piece in [self.W_QUEEN, self.W_ROOK, self.W_BISHOP, self.W_KNIGHT]:
                            if not white_moving:
                                piece = -piece
                            moves.append((pos, new_pos, piece))
                    else:
                        moves.append((pos, new_pos, None))
                # En passant
                elif self.en_passant_square == new_pos:
                    moves.append((pos, new_pos, None))
        
        return moves
    
    def generate_knight_moves(self, pos: int, white_moving: bool) -> List[Tuple[int, int, None]]:
        """Generate all legal knight moves from a position"""
        moves = []
        row, col = self.index_to_pos(pos)
        knight_moves = [(-2,-1), (-2,1), (-1,-2), (-1,2), (1,-2), (1,2), (2,-1), (2,1)]
        
        for dr, dc in knight_moves:
            new_row, new_col = row + dr, col + dc
            if self.is_valid_square(new_row, new_col):
                new_pos = self.pos_to_index(new_row, new_col)
                target = self.board[new_pos]
                if target == self.EMPTY or self.is_enemy_piece(target, white_moving):
                    moves.append((pos, new_pos, None))
        
        return moves
    
    def generate_sliding_moves(self, pos: int, white_moving: bool, directions: List[Tuple[int, int]]) -> List[Tuple[int, int, None]]:
        """Generate moves for sliding pieces (bishop, rook, queen)"""
        moves = []
        row, col = self.index_to_pos(pos)
        
        for dr, dc in directions:
            new_row, new_col = row + dr, col + dc
            while self.is_valid_square(new_row, new_col):
                new_pos = self.pos_to_index(new_row, new_col)
                target = self.board[new_pos]
                
                if target == self.EMPTY:
                    moves.append((pos, new_pos, None))
                elif self.is_enemy_piece(target, white_moving):
                    moves.append((pos, new_pos, None))
                    break
                else:
                    break
                
                new_row += dr
                new_col += dc
        
        return moves
    
    def generate_king_moves(self, pos: int, white_moving: bool) -> List[Tuple[int, int, None]]:
        """Generate all legal king moves including castling"""
        moves = []
        row, col = self.index_to_pos(pos)
        
        # Normal king moves
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                new_row, new_col = row + dr, col + dc
                if self.is_valid_square(new_row, new_col):
                    new_pos = self.pos_to_index(new_row, new_col)
                    target = self.board[new_pos]
                    if target == self.EMPTY or self.is_enemy_piece(target, white_moving):
                        moves.append((pos, new_pos, None))
        
        # Castling
        if white_moving:
            if self.castle_rights['wk']:
                if self.board[61] == self.EMPTY and self.board[62] == self.EMPTY:
                    if not self.is_square_attacked(60, False) and not self.is_square_attacked(61, False):
                        moves.append((60, 62, None))  # Kingside castle
            if self.castle_rights['wq']:
                if self.board[59] == self.EMPTY and self.board[58] == self.EMPTY and self.board[57] == self.EMPTY:
                    if not self.is_square_attacked(60, False) and not self.is_square_attacked(59, False):
                        moves.append((60, 58, None))  # Queenside castle
        else:
            if self.castle_rights['bk']:
                if self.board[5] == self.EMPTY and self.board[6] == self.EMPTY:
                    if not self.is_square_attacked(4, True) and not self.is_square_attacked(5, True):
                        moves.append((4, 6, None))
            if self.castle_rights['bq']:
                if self.board[3] == self.EMPTY and self.board[2] == self.EMPTY and self.board[1] == self.EMPTY:
                    if not self.is_square_attacked(4, True) and not self.is_square_attacked(3, True):
                        moves.append((4, 2, None))
        
        return moves
    
    def generate_pseudo_legal_moves(self, white_moving: bool = None) -> List[Tuple[int, int, Optional[int]]]:
        """Generate all pseudo-legal moves (may leave king in check)"""
        if white_moving is None:
            white_moving = self.white_to_move
            
        moves = []
        
        for pos in range(64):
            piece = self.board[pos]
            if not self.is_own_piece(piece, white_moving):
                continue
            
            piece_type = abs(piece)
            
            if piece_type == abs(self.W_PAWN):
                moves.extend(self.generate_pawn_moves(pos, white_moving))
            elif piece_type == abs(self.W_KNIGHT):
                moves.extend(self.generate_knight_moves(pos, white_moving))
            elif piece_type == abs(self.W_BISHOP):
                directions = [(-1,-1), (-1,1), (1,-1), (1,1)]
                moves.extend(self.generate_sliding_moves(pos, white_moving, directions))
            elif piece_type == abs(self.W_ROOK):
                directions = [(-1,0), (1,0), (0,-1), (0,1)]
                moves.extend(self.generate_sliding_moves(pos, white_moving, directions))
            elif piece_type == abs(self.W_QUEEN):
                directions = [(-1,-1), (-1,1), (1,-1), (1,1), (-1,0), (1,0), (0,-1), (0,1)]
                moves.extend(self.generate_sliding_moves(pos, white_moving, directions))
            elif piece_type == abs(self.W_KING):
                moves.extend(self.generate_king_moves(pos, white_moving))
        
        return moves
    
    def is_square_attacked(self, square: int, by_white: bool) -> bool:
        """Check if a square is attacked by a given color"""
        row, col = self.index_to_pos(square)
        
        # Check pawn attacks
        pawn_dir = 1 if by_white else -1
        pawn = self.W_PAWN if by_white else self.B_PAWN
        for dc in [-1, 1]:
            new_row = row + pawn_dir
            new_col = col + dc
            if self.is_valid_square(new_row, new_col):
                pos = self.pos_to_index(new_row, new_col)
                if self.board[pos] == pawn:
                    return True
        
        # Check knight attacks
        knight = self.W_KNIGHT if by_white else self.B_KNIGHT
        knight_moves = [(-2,-1), (-2,1), (-1,-2), (-1,2), (1,-2), (1,2), (2,-1), (2,1)]
        for dr, dc in knight_moves:
            new_row, new_col = row + dr, col + dc
            if self.is_valid_square(new_row, new_col):
                pos = self.pos_to_index(new_row, new_col)
                if self.board[pos] == knight:
                    return True
        
        # Check bishop/queen diagonal attacks
        bishop = self.W_BISHOP if by_white else self.B_BISHOP
        queen = self.W_QUEEN if by_white else self.B_QUEEN
        for dr, dc in [(-1,-1), (-1,1), (1,-1), (1,1)]:
            new_row, new_col = row + dr, col + dc
            while self.is_valid_square(new_row, new_col):
                pos = self.pos_to_index(new_row, new_col)
                piece = self.board[pos]
                if piece != self.EMPTY:
                    if piece == bishop or piece == queen:
                        return True
                    break
                new_row += dr
                new_col += dc
        
        # Check rook/queen straight attacks
        rook = self.W_ROOK if by_white else self.B_ROOK
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            new_row, new_col = row + dr, col + dc
            while self.is_valid_square(new_row, new_col):
                pos = self.pos_to_index(new_row, new_col)
                piece = self.board[pos]
                if piece != self.EMPTY:
                    if piece == rook or piece == queen:
                        return True
                    break
                new_row += dr
                new_col += dc
        
        # Check king attacks
        king = self.W_KING if by_white else self.B_KING
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                new_row, new_col = row + dr, col + dc
                if self.is_valid_square(new_row, new_col):
                    pos = self.pos_to_index(new_row, new_col)
                    if self.board[pos] == king:
                        return True
        
        return False
    
    def is_in_check(self, white_king: bool) -> bool:
        """Check if the king of the given color is in check"""
        king = self.W_KING if white_king else self.B_KING
        king_pos = self.board.index(king)
        return self.is_square_attacked(king_pos, not white_king)
    
    def make_move(self, move: Tuple[int, int, Optional[int]]) -> bool:
        """Make a move on the board. Returns True if move was legal."""
        from_pos, to_pos, promotion = move
        
        # Store state for undo
        old_state = {
            'board': self.board[:],
            'castle_rights': self.castle_rights.copy(),
            'en_passant': self.en_passant_square,
            'halfmove': self.halfmove_clock
        }
        
        piece = self.board[from_pos]
        captured = self.board[to_pos]
        
        # Handle en passant capture
        if abs(piece) == abs(self.W_PAWN) and to_pos == self.en_passant_square and captured == self.EMPTY:
            direction = -1 if self.white_to_move else 1
            capture_pos = to_pos + direction * 8
            self.board[capture_pos] = self.EMPTY
        
        # Make the move
        self.board[to_pos] = piece
        self.board[from_pos] = self.EMPTY
        
        # Handle promotion
        if promotion is not None:
            self.board[to_pos] = promotion
        
        # Handle castling
        if abs(piece) == abs(self.W_KING):
            if abs(to_pos - from_pos) == 2:
                if to_pos > from_pos:  # Kingside
                    rook_from = from_pos + 3
                    rook_to = from_pos + 1
                else:  # Queenside
                    rook_from = from_pos - 4
                    rook_to = from_pos - 1
                self.board[rook_to] = self.board[rook_from]
                self.board[rook_from] = self.EMPTY
        
        # Check if move leaves own king in check
        if self.is_in_check(self.white_to_move):
            # Undo move
            self.board = old_state['board']
            self.castle_rights = old_state['castle_rights']
            self.en_passant_square = old_state['en_passant']
            self.halfmove_clock = old_state['halfmove']
            return False
        
        # Update en passant square
        self.en_passant_square = None
        if abs(piece) == abs(self.W_PAWN) and abs(to_pos - from_pos) == 16:
            self.en_passant_square = (from_pos + to_pos) // 2
        
        # Update castling rights
        if piece == self.W_KING:
            self.castle_rights['wk'] = False
            self.castle_rights['wq'] = False
        elif piece == self.B_KING:
            self.castle_rights['bk'] = False
            self.castle_rights['bq'] = False
        elif piece == self.W_ROOK:
            if from_pos == 56:
                self.castle_rights['wq'] = False
            elif from_pos == 63:
                self.castle_rights['wk'] = False
        elif piece == self.B_ROOK:
            if from_pos == 0:
                self.castle_rights['bq'] = False
            elif from_pos == 7:
                self.castle_rights['bk'] = False
        
        # Update halfmove clock
        if abs(piece) == abs(self.W_PAWN) or captured != self.EMPTY:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1
        
        # Update move counters
        self.white_to_move = not self.white_to_move
        if self.white_to_move:
            self.fullmove_number += 1
        
        self.move_history.append((move, old_state))
        return True
    
    def undo_move(self):
        """Undo the last move"""
        if not self.move_history:
            return
        
        move, old_state = self.move_history.pop()
        self.board = old_state['board']
        self.castle_rights = old_state['castle_rights']
        self.en_passant_square = old_state['en_passant']
        self.halfmove_clock = old_state['halfmove']
        self.white_to_move = not self.white_to_move
        if self.white_to_move:
            self.fullmove_number -= 1
    
    def generate_legal_moves(self) -> List[Tuple[int, int, Optional[int]]]:
        """Generate all legal moves"""
        pseudo_legal = self.generate_pseudo_legal_moves()
        legal = []
        
        for move in pseudo_legal:
            if self.make_move(move):
                legal.append(move)
                self.undo_move()
        
        return legal
    
    def is_checkmate(self) -> bool:
        """Check if current position is checkmate"""
        return self.is_in_check(self.white_to_move) and len(self.generate_legal_moves()) == 0
    
    def is_stalemate(self) -> bool:
        """Check if current position is stalemate"""
        return not self.is_in_check(self.white_to_move) and len(self.generate_legal_moves()) == 0
    
    def is_draw(self) -> bool:
        """Check if the game is a draw"""
        return self.halfmove_clock >= 100 or self.is_stalemate()
    
    def evaluate_position(self) -> int:
        """
        Evaluate the current position.
        Positive score favors white, negative favors black.
        """
        score = 0
        
        for pos in range(64):
            piece = self.board[pos]
            if piece == self.EMPTY:
                continue
            
            # Material value
            score += self.PIECE_VALUES[piece]
            
            # Positional value
            piece_type = abs(piece)
            row, col = self.index_to_pos(pos)
            
            # Flip row for black pieces
            table_idx = pos if piece > 0 else (7 - row) * 8 + col
            
            if piece_type == abs(self.W_PAWN):
                bonus = self.PAWN_TABLE[table_idx]
            elif piece_type == abs(self.W_KNIGHT):
                bonus = self.KNIGHT_TABLE[table_idx]
            elif piece_type == abs(self.W_BISHOP):
                bonus = self.BISHOP_TABLE[table_idx]
            elif piece_type == abs(self.W_ROOK):
                bonus = self.ROOK_TABLE[table_idx]
            elif piece_type == abs(self.W_QUEEN):
                bonus = self.QUEEN_TABLE[table_idx]
            elif piece_type == abs(self.W_KING):
                bonus = self.KING_MIDDLE_TABLE[table_idx]
            else:
                bonus = 0
            
            score += bonus if piece > 0 else -bonus
        
        return score
    
    def order_moves(self, moves: List[Tuple[int, int, Optional[int]]]) -> List[Tuple[int, int, Optional[int]]]:
        """
        Order moves for better alpha-beta pruning.
        Priority: captures, promotions, then others.
        """
        def move_score(move):
            from_pos, to_pos, promotion = move
            score = 0
            
            # Prioritize captures
            captured = self.board[to_pos]
            if captured != self.EMPTY:
                # MVV-LVA: Most Valuable Victim - Least Valuable Attacker
                score += 10 * abs(self.PIECE_VALUES[captured])
                score -= abs(self.PIECE_VALUES[self.board[from_pos]])
            
            # Prioritize promotions
            if promotion is not None:
                score += 900
            
            return score
        
        return sorted(moves, key=move_score, reverse=True)
    
    def alpha_beta(self, depth: int, alpha: int, beta: int, maximizing: bool) -> int:
        """
        Alpha-beta pruning search algorithm.
        Returns the evaluation of the best move.
        """
        self.nodes_searched += 1
        
        # Check for terminal states
        if depth == 0:
            return self.evaluate_position()
        
        if self.is_checkmate():
            return -100000 if maximizing else 100000
        
        if self.is_draw():
            return 0
        
        moves = self.generate_legal_moves()
        moves = self.order_moves(moves)
        
        if maximizing:
            max_eval = float('-inf')
            for move in moves:
                self.make_move(move)
                eval_score = self.alpha_beta(depth - 1, alpha, beta, False)
                self.undo_move()
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # Beta cutoff
            return max_eval
        else:
            min_eval = float('inf')
            for move in moves:
                self.make_move(move)
                eval_score = self.alpha_beta(depth - 1, alpha, beta, True)
                self.undo_move()
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break  # Alpha cutoff
            return min_eval
    
    def find_best_move(self, depth: int = 4) -> Optional[Tuple[int, int, Optional[int]]]:
        """
        Find the best move using iterative deepening and alpha-beta pruning.
        """
        self.nodes_searched = 0
        start_time = time.time()
        
        legal_moves = self.generate_legal_moves()
        if not legal_moves:
            return None
        
        best_move = legal_moves[0]
        best_score = float('-inf') if self.white_to_move else float('inf')
        
        # Iterative deepening
        for current_depth in range(1, depth + 1):
            moves = self.order_moves(legal_moves)
            
            for move in moves:
                self.make_move(move)
                
                if self.white_to_move:  # We just made a black move
                    score = self.alpha_beta(current_depth - 1, float('-inf'), float('inf'), True)
                else:  # We just made a white move
                    score = self.alpha_beta(current_depth - 1, float('-inf'), float('inf'), False)
                
                self.undo_move()
                
                # Update best move
                if self.white_to_move:
                    if score > best_score:
                        best_score = score
                        best_move = move
                else:
                    if score < best_score:
                        best_score = score
                        best_move = move
        
        elapsed = time.time() - start_time
        print(f"Depth: {depth}, Nodes: {self.nodes_searched}, Time: {elapsed:.2f}s, Score: {best_score}")
        
        return best_move
    
    def algebraic_to_index(self, square: str) -> int:
        """Convert algebraic notation (e.g., 'e4') to board index"""
        col = ord(square[0]) - ord('a')
        row = 8 - int(square[1])
        return self.pos_to_index(row, col)
    
    def index_to_algebraic(self, index: int) -> str:
        """Convert board index to algebraic notation"""
        row, col = self.index_to_pos(index)
        return chr(col + ord('a')) + str(8 - row)
    
    def move_to_algebraic(self, move: Tuple[int, int, Optional[int]]) -> str:
        """Convert a move tuple to algebraic notation"""
        from_pos, to_pos, promotion = move
        result = self.index_to_algebraic(from_pos) + self.index_to_algebraic(to_pos)
        if promotion:
            piece_char = {
                abs(self.W_QUEEN): 'q',
                abs(self.W_ROOK): 'r',
                abs(self.W_BISHOP): 'b',
                abs(self.W_KNIGHT): 'n'
            }
            result += piece_char[abs(promotion)]
        return result
    
    def algebraic_to_move(self, algebraic: str) -> Optional[Tuple[int, int, Optional[int]]]:
        """Convert algebraic notation to a move tuple"""
        if len(algebraic) < 4:
            return None
        
        from_sq = algebraic[:2]
        to_sq = algebraic[2:4]
        from_pos = self.algebraic_to_index(from_sq)
        to_pos = self.algebraic_to_index(to_sq)
        
        promotion = None
        if len(algebraic) == 5:
            promo_char = algebraic[4]
            piece_map = {
                'q': self.W_QUEEN if self.white_to_move else self.B_QUEEN,
                'r': self.W_ROOK if self.white_to_move else self.B_ROOK,
                'b': self.W_BISHOP if self.white_to_move else self.B_BISHOP,
                'n': self.W_KNIGHT if self.white_to_move else self.B_KNIGHT
            }
            promotion = piece_map.get(promo_char)
        
        return (from_pos, to_pos, promotion)
    
    def print_board(self):
        """Print the current board state (white at bottom, black at top)"""
        piece_symbols = {
            0: '.',
            1: '♙', 2: '♘', 3: '♗', 4: '♖', 5: '♕', 6: '♔',
            -1: '♟', -2: '♞', -3: '♝', -4: '♜', -5: '♛', -6: '♚'
        }
        
        print("\n  a b c d e f g h")
        # Print from rank 8 to rank 1 (black at top, white at bottom)
        for row in range(8):
            print(8 - row, end=' ')
            for col in range(8):
                piece = self.board[self.pos_to_index(row, col)]
                print(piece_symbols[piece], end=' ')
            print(8 - row)
        print("  a b c d e f g h\n")


def play_game():
    """Simple text-based chess game - Human (White) vs AI (Black)"""
    engine = ChessEngine()
    
    print("=" * 50)
    print("Chess Engine - Human (White) vs AI (Black)")
    print("=" * 50)
    print("\nHow to play:")
    print("- You are WHITE (bottom of board)")
    print("- AI is BLACK (top of board)")
    print("- Enter moves in algebraic notation (e.g., e2e4)")
    print("- Type 'quit' to exit")
    print("- Type 'undo' to take back your last move")
    print("- AI will respond automatically after your move")
    print()
    
    while True:
        engine.print_board()
        
        # Check game state
        if engine.is_checkmate():
            winner = "Black (AI)" if engine.white_to_move else "White (You)"
            print(f"Checkmate! {winner} wins!")
            break
        
        if engine.is_draw():
            print("Draw!")
            break
        
        if engine.is_in_check(engine.white_to_move):
            print("Check!")
        
        # White's turn (Human)
        if engine.white_to_move:
            print("Your turn (White)")
            
            # Get user input
            user_input = input("Enter your move: ").strip().lower()
            
            if user_input == 'quit':
                print("Thanks for playing!")
                break
            
            if user_input == 'undo':
                # Undo both the AI's last move and the human's last move
                if len(engine.move_history) >= 2:
                    engine.undo_move()  # Undo AI's move
                    engine.undo_move()  # Undo human's move
                    print("Undid last 2 moves (yours and AI's)")
                elif len(engine.move_history) == 1:
                    engine.undo_move()
                    print("Undid your last move")
                else:
                    print("No moves to undo!")
                continue
            
            # Parse and make move
            move = engine.algebraic_to_move(user_input)
            if move is None:
                print("Invalid move format! Use format like: e2e4")
                continue
            
            # Check if move is legal
            legal_moves = engine.generate_legal_moves()
            if move not in legal_moves:
                print("Illegal move! Try again.")
                print(f"Legal moves from {user_input[:2]}: ", end="")
                from_sq_moves = [engine.move_to_algebraic(m) for m in legal_moves if engine.index_to_algebraic(m[0]) == user_input[:2]]
                if from_sq_moves:
                    print(", ".join(from_sq_moves[:10]))  # Show first 10
                else:
                    print("No legal moves from that square")
                continue
            
            if not engine.make_move(move):
                print("Illegal move!")
                continue
            
            print(f"You played: {engine.move_to_algebraic(move)}")
            print()
        
        # Black's turn (AI)
        else:
            print("AI is thinking...")
            start_time = time.time()
            
            best_move = engine.find_best_move(depth=4)
            
            if best_move is None:
                print("AI has no legal moves!")
                break
            
            elapsed = time.time() - start_time
            engine.make_move(best_move)
            print(f"AI played: {engine.move_to_algebraic(best_move)} (took {elapsed:.1f}s)")
            print()


if __name__ == "__main__":
    play_game()