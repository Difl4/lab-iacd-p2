//! The same four kernels as the Numba benchmark, on a 128 x 128 torus, behind a C ABI for ctypes.
//! BFS on the uint8 board (0 free); bitboards as one u128 per row (bit c = column c, 1 = free).

const N: usize = 128;

fn wrap_neighbours(r: usize, c: usize) -> [(usize, usize); 4] {
    let up = if r == 0 { N - 1 } else { r - 1 };
    let down = if r == N - 1 { 0 } else { r + 1 };
    let left = if c == 0 { N - 1 } else { c - 1 };
    let right = if c == N - 1 { 0 } else { c + 1 };
    [(up, c), (r, right), (down, c), (r, left)]
}

/// Free cells reachable from (r, c), not counting (r, c).
pub fn space_bfs(board: &[u8], r: usize, c: usize) -> i64 {
    let mut seen = vec![false; N * N];
    let mut queue = Vec::with_capacity(N * N);
    seen[r * N + c] = true;
    queue.push((r, c));
    let mut head = 0;
    while head < queue.len() {
        let (cr, cc) = queue[head];
        head += 1;
        for (nr, nc) in wrap_neighbours(cr, cc) {
            let i = nr * N + nc;
            if !seen[i] && board[i] == 0 {
                seen[i] = true;
                queue.push((nr, nc));
            }
        }
    }
    queue.len() as i64 - 1
}

/// Every cell one step from `front[row]`: left and right by rotating the row, up and down from the
/// neighbouring rows.
#[inline(always)]
fn dilate(front: &[u128; N], row: usize) -> u128 {
    let f = front[row];
    f.rotate_left(1) | f.rotate_right(1) | front[(row + N - 1) % N] | front[(row + 1) % N]
}

/// The same count as `space_bfs`, by bitboard flood fill visiting only the rows next to the frontier.
pub fn space_bb(free: &[u128; N], r: usize, c: usize) -> i64 {
    let mut reach = [0u128; N];
    let mut front = [0u128; N];
    let mut next = [0u128; N];
    let mut active = vec![r];
    let mut candidates = Vec::with_capacity(N);
    let mut stamp = [0u32; N];
    front[r] = 1u128 << c;
    reach[r] = front[r];
    let (mut count, mut wave) = (0i64, 0u32);
    while !active.is_empty() {
        wave += 1;
        candidates.clear();
        for &a in &active {
            for row in [(a + N - 1) % N, a, (a + 1) % N] {
                if stamp[row] != wave {
                    stamp[row] = wave;
                    candidates.push(row);
                }
            }
        }
        for &row in &candidates {
            next[row] = dilate(&front, row) & free[row] & !reach[row];
        }
        for &a in &active {
            front[a] = 0;
        }
        active.clear();
        for &row in &candidates {
            if next[row] != 0 {
                front[row] = next[row];
                reach[row] |= next[row];
                count += next[row].count_ones() as i64;
                active.push(row);
            }
        }
    }
    count
}

/// Free cells each living rider reaches strictly first; ties belong to nobody, and so does every
/// cell first reached through a tie.
pub fn territory_bfs(board: &[u8], heads: &[(usize, usize)], alive: &[bool], counts: &mut [i32]) {
    const NOBODY: i32 = -2;
    let mut dist = vec![-1i32; N * N];
    let mut owner = vec![-1i32; N * N];
    let mut queue = Vec::with_capacity(N * N + heads.len());
    for (i, &(r, c)) in heads.iter().enumerate() {
        if alive[i] {
            let k = r * N + c;
            dist[k] = 0;
            owner[k] = if owner[k] == -1 { i as i32 } else { NOBODY };
            queue.push((r, c));
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let (r, c) = queue[head];
        head += 1;
        let d = dist[r * N + c] + 1;
        let o = owner[r * N + c];
        for (nr, nc) in wrap_neighbours(r, c) {
            let k = nr * N + nc;
            if board[k] != 0 {
                continue;
            }
            if dist[k] == -1 {
                dist[k] = d;
                owner[k] = o;
                queue.push((nr, nc));
            } else if dist[k] == d && owner[k] != o {
                owner[k] = NOBODY;
            }
        }
    }
    counts.iter_mut().for_each(|x| *x = 0);
    for &(r, c) in &queue {
        let k = r * N + c;
        if dist[k] > 0 && owner[k] >= 0 {
            counts[owner[k] as usize] += 1;
        }
    }
}

/// The same counts as `territory_bfs`, one bitboard frontier per rider plus one for nobody.
pub fn territory_bb(free: &[u128; N], heads: &[(usize, usize)], alive: &[bool], counts: &mut [i32]) {
    let riders = heads.len();
    let nobody = riders;
    let mut front = vec![[0u128; N]; riders + 1];
    let mut next = vec![[0u128; N]; riders + 1];
    let mut visited = [0u128; N];
    for (i, &(r, c)) in heads.iter().enumerate() {
        if alive[i] {
            let bit = 1u128 << c;
            if visited[r] & bit != 0 {
                for f in front.iter_mut().take(riders) {
                    f[r] &= !bit;
                }
                front[nobody][r] |= bit;
            } else {
                front[i][r] |= bit;
            }
            visited[r] |= bit;
        }
    }
    let mut active: Vec<Vec<usize>> = front
        .iter()
        .map(|f| (0..N).filter(|&row| f[row] != 0).collect())
        .collect();
    let mut candidates: Vec<Vec<usize>> = vec![Vec::with_capacity(N); riders + 1];
    let mut stamp = [0u64; N];
    let mut tick = 0u64;
    counts.iter_mut().for_each(|x| *x = 0);
    loop {
        let mut once = [0u128; N];
        let mut twice = [0u128; N];
        let mut any = false;
        for lab in 0..=riders {
            tick += 1;
            candidates[lab].clear();
            for &a in &active[lab] {
                for row in [(a + N - 1) % N, a, (a + 1) % N] {
                    if stamp[row] != tick {
                        stamp[row] = tick;
                        candidates[lab].push(row);
                    }
                }
            }
            for &row in &candidates[lab] {
                let e = dilate(&front[lab], row) & free[row] & !visited[row];
                next[lab][row] = e;
                if e != 0 {
                    any = true;
                    twice[row] |= once[row] & e;
                    once[row] |= e;
                }
            }
        }
        if !any {
            return;
        }
        for lab in 0..=riders {
            for &a in &active[lab] {
                front[lab][a] = 0;
            }
            active[lab].clear();
        }
        for lab in 0..riders {
            for &row in &candidates[lab] {
                let e = next[lab][row] & !twice[row];
                next[lab][row] = 0;
                if e != 0 {
                    front[lab][row] = e;
                    counts[lab] += e.count_ones() as i32;
                    active[lab].push(row);
                }
            }
        }
        for &row in &candidates[nobody] {
            front[nobody][row] = next[nobody][row];
            next[nobody][row] = 0;
        }
        for row in 0..N {
            front[nobody][row] |= twice[row];
            if front[nobody][row] != 0 {
                active[nobody].push(row);
            }
            visited[row] |= once[row];
        }
    }
}

// --- C ABI for the Python benchmark ---------------------------------------------------------------

unsafe fn rows(free: *const u64) -> [u128; N] {
    let words = std::slice::from_raw_parts(free, 2 * N);
    std::array::from_fn(|r| words[2 * r] as u128 | (words[2 * r + 1] as u128) << 64)
}

unsafe fn riders(heads: *const i32, alive: *const bool, n: i32) -> (Vec<(usize, usize)>, &'static [bool]) {
    let h = std::slice::from_raw_parts(heads, 2 * n as usize);
    let heads = (0..n as usize).map(|i| (h[2 * i] as usize, h[2 * i + 1] as usize)).collect();
    (heads, std::slice::from_raw_parts(alive, n as usize))
}

#[no_mangle]
pub unsafe extern "C" fn rs_space_bfs(board: *const u8, r: i32, c: i32) -> i64 {
    space_bfs(std::slice::from_raw_parts(board, N * N), r as usize, c as usize)
}

#[no_mangle]
pub unsafe extern "C" fn rs_space_bb(free: *const u64, r: i32, c: i32) -> i64 {
    space_bb(&rows(free), r as usize, c as usize)
}

#[no_mangle]
pub unsafe extern "C" fn rs_territory_bfs(board: *const u8, heads: *const i32, alive: *const bool, n: i32, out: *mut i32) {
    let (heads, alive) = riders(heads, alive, n);
    territory_bfs(std::slice::from_raw_parts(board, N * N), &heads, alive,
                  std::slice::from_raw_parts_mut(out, n as usize));
}

#[no_mangle]
pub unsafe extern "C" fn rs_territory_bb(free: *const u64, heads: *const i32, alive: *const bool, n: i32, out: *mut i32) {
    let (heads, alive) = riders(heads, alive, n);
    territory_bb(&rows(free), &heads, alive, std::slice::from_raw_parts_mut(out, n as usize));
}

/// Does nothing: the cost of one call from Python, measured by bench.py.
#[no_mangle]
pub extern "C" fn rs_noop(_board: *const u8, _r: i32, _c: i32) -> i64 {
    0
}
