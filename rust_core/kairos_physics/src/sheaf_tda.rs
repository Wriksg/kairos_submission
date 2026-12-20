// PILLAR 3: Exact Z_2 boundary-matrix persistent homology (b0, b1) + Cellular Sheaf Dirichlet Energy
use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct PersistenceResult {
    pub b0_pairs: Vec<(f64, f64)>,
    pub b1_pairs: Vec<(f64, f64)>,
    pub b0_essential: Vec<f64>,
    pub b1_essential: Vec<f64>,
    pub b0_dry_total_persistence: f64,
    pub b0_largest_dry_frac: f64,
    pub tda_coalescence_b0: f64,
    pub tda_ring_persistence_b1: f64,
}

#[derive(Clone, Debug)]
struct Simplex {
    dim: u8,
    filt: f64,
    verts: Vec<usize>,
}

#[inline]
fn xor_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn dsu_union(parent: &mut [usize], size: &mut [usize], a: usize, b: usize) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra == rb {
        return;
    }
    if size[ra] < size[rb] {
        parent[ra] = rb;
        size[rb] += size[ra];
    } else {
        parent[rb] = ra;
        size[ra] += size[rb];
    }
}

/// Exact Z_2 boundary-matrix column reduction for 0D (beta_0) and 1D (beta_1) sublevel-set persistence.
pub fn compute_persistence(
    sma_values: &[f64],
    vertices: &[String],
    edges: &[(usize, usize)],
    triangles: &[(usize, usize, usize)],
    dry_threshold: f64,
) -> PersistenceResult {
    let n_v = sma_values.len().min(vertices.len());
    if n_v == 0 {
        return PersistenceResult {
            b0_pairs: vec![],
            b1_pairs: vec![],
            b0_essential: vec![],
            b1_essential: vec![],
            b0_dry_total_persistence: 0.0,
            b0_largest_dry_frac: 0.0,
            tda_coalescence_b0: 0.0,
            tda_ring_persistence_b1: 0.0,
        };
    }

    let mut simplices: Vec<Simplex> = Vec::with_capacity(n_v + edges.len() + triangles.len());
    for v in 0..n_v {
        let f = if sma_values[v].is_finite() { sma_values[v] } else { 0.0 };
        simplices.push(Simplex { dim: 0, filt: f, verts: vec![v] });
    }
    for &(u_raw, v_raw) in edges {
        if u_raw >= n_v || v_raw >= n_v || u_raw == v_raw {
            continue;
        }
        let (u, v) = if u_raw < v_raw { (u_raw, v_raw) } else { (v_raw, u_raw) };
        let f = sma_values[u].max(sma_values[v]);
        simplices.push(Simplex { dim: 1, filt: f, verts: vec![u, v] });
    }
    for &(a_raw, b_raw, c_raw) in triangles {
        if a_raw >= n_v || b_raw >= n_v || c_raw >= n_v {
            continue;
        }
        let mut vs = [a_raw, b_raw, c_raw];
        vs.sort_unstable();
        if vs[0] == vs[1] || vs[1] == vs[2] {
            continue;
        }
        let f = sma_values[vs[0]].max(sma_values[vs[1]]).max(sma_values[vs[2]]);
        simplices.push(Simplex { dim: 2, filt: f, verts: vec![vs[0], vs[1], vs[2]] });
    }

    simplices.sort_by(|a, b| {
        a.filt
            .total_cmp(&b.filt)
            .then_with(|| a.dim.cmp(&b.dim))
            .then_with(|| a.verts.cmp(&b.verts))
    });

    // Deduplicate any duplicate edges/triangles while preserving sorted order
    let mut vert_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n_v);
    let mut edge_to_idx: HashMap<(usize, usize), usize> = HashMap::with_capacity(edges.len());
    let mut dedup: Vec<Simplex> = Vec::with_capacity(simplices.len());

    for s in simplices {
        match s.dim {
            0 => {
                let v = s.verts[0];
                if !vert_to_idx.contains_key(&v) {
                    vert_to_idx.insert(v, dedup.len());
                    dedup.push(s);
                }
            }
            1 => {
                let e = (s.verts[0], s.verts[1]);
                if !edge_to_idx.contains_key(&e) {
                    edge_to_idx.insert(e, dedup.len());
                    dedup.push(s);
                }
            }
            _ => dedup.push(s),
        }
    }

    let m = dedup.len();
    let mut cols: Vec<Vec<usize>> = Vec::with_capacity(m);
    for s in &dedup {
        match s.dim {
            0 => cols.push(Vec::new()),
            1 => {
                let mut b = vec![vert_to_idx[&s.verts[0]], vert_to_idx[&s.verts[1]]];
                b.sort_unstable();
                cols.push(b);
            }
            _ => {
                let (a, b, c) = (s.verts[0], s.verts[1], s.verts[2]);
                let mut bd = Vec::with_capacity(3);
                if let Some(&i) = edge_to_idx.get(&(a, b)) { bd.push(i); }
                if let Some(&i) = edge_to_idx.get(&(a, c)) { bd.push(i); }
                if let Some(&i) = edge_to_idx.get(&(b, c)) { bd.push(i); }
                bd.sort_unstable();
                cols.push(bd);
            }
        }
    }

    // Standard left-to-right Z_2 column reduction
    let mut low_to_col: HashMap<usize, usize> = HashMap::new();
    let mut is_pivot: Vec<bool> = vec![false; m];
    let mut is_killer: Vec<bool> = vec![false; m];
    let mut b0_pairs: Vec<(f64, f64)> = Vec::new();
    let mut b1_pairs: Vec<(f64, f64)> = Vec::new();

    for j in 0..m {
        while let Some(&pivot) = cols[j].last() {
            if let Some(&prev_col) = low_to_col.get(&pivot) {
                let reduced = xor_sorted(&cols[j], &cols[prev_col]);
                cols[j] = reduced;
            } else {
                low_to_col.insert(pivot, j);
                is_pivot[pivot] = true;
                is_killer[j] = true;
                let birth = dedup[pivot].filt;
                let death = dedup[j].filt;
                if death > birth {
                    if dedup[pivot].dim == 0 && dedup[j].dim == 1 {
                        b0_pairs.push((birth, death));
                    } else if dedup[pivot].dim == 1 && dedup[j].dim == 2 {
                        b1_pairs.push((birth, death));
                    }
                }
                break;
            }
        }
    }

    let mut b0_essential: Vec<f64> = Vec::new();
    let mut b1_essential: Vec<f64> = Vec::new();
    for i in 0..m {
        if !is_pivot[i] && !is_killer[i] {
            if dedup[i].dim == 0 {
                b0_essential.push(dedup[i].filt);
            } else if dedup[i].dim == 1 && cols[i].is_empty() {
                b1_essential.push(dedup[i].filt);
            }
        }
    }

    let b0_dry_total_persistence: f64 = b0_pairs
        .iter()
        .filter(|&&(b, _)| b <= dry_threshold)
        .map(|&(b, d)| d - b)
        .sum();
    let tda_ring_persistence_b1: f64 = b1_pairs.iter().map(|&(b, d)| d - b).sum();

    // Largest connected dry component fraction at dry_threshold
    let mut parent: Vec<usize> = (0..n_v).collect();
    let mut size: Vec<usize> = vec![1; n_v];
    let dry_flag: Vec<bool> = (0..n_v).map(|v| sma_values[v] <= dry_threshold).collect();
    for &(u, v) in edges {
        if u < n_v && v < n_v && dry_flag[u] && dry_flag[v] {
            dsu_union(&mut parent, &mut size, u, v);
        }
    }
    let mut max_dry_comp = 0usize;
    for v in 0..n_v {
        if dry_flag[v] {
            let r = dsu_find(&mut parent, v);
            if size[r] > max_dry_comp {
                max_dry_comp = size[r];
            }
        }
    }
    let b0_largest_dry_frac = max_dry_comp as f64 / n_v as f64;

    PersistenceResult {
        b0_pairs,
        b1_pairs,
        b0_essential,
        b1_essential,
        b0_dry_total_persistence,
        b0_largest_dry_frac,
        tda_coalescence_b0: b0_dry_total_persistence,
        tda_ring_persistence_b1,
    }
}

/// Cellular Sheaf Dirichlet Energy: E_F(x) = sum_e w_e * ||T_e * x_u - x_v||_2^2
pub fn compute_sheaf_energy(
    stalks: &[[f64; 2]],
    river_edges: &[(usize, usize, [[f64; 2]; 2])],
    weights: Option<&[f64]>,
) -> (f64, Vec<f64>) {
    let mut per_edge = Vec::with_capacity(river_edges.len());
    let mut total = 0.0;
    for (idx, &(u, v, t_mat)) in river_edges.iter().enumerate() {
        if u >= stalks.len() || v >= stalks.len() {
            per_edge.push(0.0);
            continue;
        }
        let w = weights.and_then(|ws| ws.get(idx).copied()).unwrap_or(1.0);
        let xu = stalks[u];
        let xv = stalks[v];
        let d0 = (t_mat[0][0] * xu[0] + t_mat[0][1] * xu[1]) - xv[0];
        let d1 = (t_mat[1][0] * xu[0] + t_mat[1][1] * xu[1]) - xv[1];
        let e = w * (d0 * d0 + d1 * d1);
        per_edge.push(e);
        total += e;
    }
    (total, per_edge)
}
