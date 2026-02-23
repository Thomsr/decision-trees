// src/main.rs
//
// Recursive minimum decision tree solver with GPU-accelerated size-2
// interception.
//
// The GPU handles:
//   - Subset pair frequency count precomputation (Kernel 1)
//   - Exhaustive (root, child, shape) search           (Kernel 2)
//
// The CPU handles everything else: recursion, caching, splitting.
//
// The GPU context is initialized once at startup with the full dataset
// uploaded to VRAM. Per-call overhead is just:
//   - Uploading the subset row indices  (S * 4 bytes)
//   - Launching two kernels
//   - Reading back 4 integers (found + root/child/shape)

use csv::ReaderBuilder;
use std::collections::HashMap;
use std::error::Error;

// ============================================================================
// GPU FFI declarations
// ============================================================================

// Minimum subset size before we bother sending to GPU.
// Below this threshold, CPU is faster due to kernel launch overhead (~10us).
// Tune based on your dataset and GPU.
const GPU_MIN_SUBSET: usize = 64;

#[link(name = "fq_solver", kind = "static")]
unsafe extern "C" {
    fn fq_gpu_init(
        col_features: *const u8,
        labels: *const u8,
        f: i32,
        n: i32,
    ) -> i32;

    fn fq_gpu_destroy();

    fn fq_gpu_solve_size2(
        subset_rows: *const u32,
        s: i32,
        out_root:  *mut i32,
        out_child: *mut i32,
        out_shape: *mut i32,
    ) -> i32;
}

// ============================================================================
// Dataset
// ============================================================================

#[derive(Clone)]
struct Dataset {
    col_features: Vec<Vec<u8>>, // col_features[f][r]
    labels: Vec<u8>,
    n_rows: usize,
    n_features: usize,
}

// ============================================================================
// Tree
// ============================================================================

#[derive(Debug, Clone)]
enum Tree {
    Leaf(u8),
    Node { feature: usize, left: Box<Tree>, right: Box<Tree> },
}

type Cache = HashMap<(Vec<usize>, usize), Option<Tree>>;

// ============================================================================
// CPU fallback: size-2 solver (used when subset is too small for GPU)
// ============================================================================

#[inline] fn cs(p: i32, n: i32) -> i32 { p.min(n) }
#[inline] fn majority_leaf(p: i32, n: i32) -> Tree {
    if p >= n { Tree::Leaf(1) } else { Tree::Leaf(0) }
}

struct SubsetFQ {
    f: usize,
    d_pos: i32,
    d_neg: i32,
    pos_single: Vec<i32>,
    neg_single: Vec<i32>,
    pos_pair: Vec<i32>,
    neg_pair: Vec<i32>,
}

impl SubsetFQ {
    fn build(dataset: &Dataset, rows: &[usize]) -> Self {
        let f = dataset.n_features;
        let mut d_pos = 0i32;
        let mut d_neg = 0i32;
        let mut pos_single = vec![0i32; f];
        let mut neg_single = vec![0i32; f];
        let mut pos_pair   = vec![0i32; f * f];
        let mut neg_pair   = vec![0i32; f * f];

        for &r in rows {
            let is_pos = dataset.labels[r] == 1;
            if is_pos { d_pos += 1; } else { d_neg += 1; }

            let active: Vec<usize> = (0..f)
                .filter(|&fi| dataset.col_features[fi][r] == 1)
                .collect();

            for &fi in &active {
                if is_pos { pos_single[fi] += 1; } else { neg_single[fi] += 1; }
                for &fj in &active {
                    if fj >= fi {
                        if is_pos { pos_pair[fi * f + fj] += 1; }
                        else       { neg_pair[fi * f + fj] += 1; }
                    }
                }
            }
        }

        for i in 0..f {
            for j in (i + 1)..f {
                pos_pair[j * f + i] = pos_pair[i * f + j];
                neg_pair[j * f + i] = neg_pair[i * f + j];
            }
        }

        SubsetFQ { f, d_pos, d_neg, pos_single, neg_single, pos_pair, neg_pair }
    }

    #[inline]
    fn pair_cells(&self, i: usize, j: usize) -> (i32,i32,i32,i32,i32,i32,i32,i32) {
        let p11 = self.pos_pair[i * self.f + j];
        let pi  = self.pos_single[i];
        let pj  = self.pos_single[j];
        let n11 = self.neg_pair[i * self.f + j];
        let ni  = self.neg_single[i];
        let nj  = self.neg_single[j];
        (p11, pj-p11, pi-p11, self.d_pos-pi-pj+p11,
         n11, nj-n11, ni-n11, self.d_neg-ni-nj+n11)
    }
}

fn cpu_solve_size2(fq: &SubsetFQ) -> Option<Tree> {
    let f = fq.f;
    for root in 0..f {
        let pos1 = fq.pos_single[root];
        let neg1 = fq.neg_single[root];
        let pos0 = fq.d_pos - pos1;
        let neg0 = fq.d_neg - neg1;

        for child in 0..f {
            if child == root { continue; }
            let (p11,p01,p10,p00,n11,n01,n10,n00) = fq.pair_cells(root, child);

            // Shape A: child on root=0 branch
            if cs(p00,n00) + cs(p01,n01) + cs(pos1,neg1) == 0 {
                return Some(Tree::Node {
                    feature: root,
                    left: Box::new(Tree::Node {
                        feature: child,
                        left:  Box::new(majority_leaf(p00,n00)),
                        right: Box::new(majority_leaf(p01,n01)),
                    }),
                    right: Box::new(majority_leaf(pos1,neg1)),
                });
            }

            // Shape B: child on root=1 branch
            if cs(pos0,neg0) + cs(p10,n10) + cs(p11,n11) == 0 {
                return Some(Tree::Node {
                    feature: root,
                    left: Box::new(majority_leaf(pos0,neg0)),
                    right: Box::new(Tree::Node {
                        feature: child,
                        left:  Box::new(majority_leaf(p10,n10)),
                        right: Box::new(majority_leaf(p11,n11)),
                    }),
                });
            }
        }
    }
    None
}

// ============================================================================
// Size-2 dispatcher: GPU if subset large enough, CPU otherwise
// ============================================================================

fn solve_size2(dataset: &Dataset, rows: &[usize]) -> Option<Tree> {
    if rows.len() >= GPU_MIN_SUBSET {
        // Convert row indices to u32 for GPU
        let subset_u32: Vec<u32> = rows.iter().map(|&r| r as u32).collect();

        let mut out_root:  i32 = 0;
        let mut out_child: i32 = 0;
        let mut out_shape: i32 = 0;

        let found = unsafe {
            fq_gpu_solve_size2(
                subset_u32.as_ptr(),
                rows.len() as i32,
                &mut out_root,
                &mut out_child,
                &mut out_shape,
            )
        };

        if found < 0 {
            eprintln!("GPU error in fq_gpu_solve_size2, falling back to CPU");
            // fall through to CPU
        } else if found == 1 {
            return Some(build_size2_tree_from_result(
                dataset, rows,
                out_root as usize,
                out_child as usize,
                out_shape,
            ));
        } else {
            return None; // GPU confirmed no perfect tree exists
        }
    }

    // CPU fallback
    let fq = SubsetFQ::build(dataset, rows);
    cpu_solve_size2(&fq)
}

/// Reconstruct the Tree struct from GPU-returned (root, child, shape).
/// Needs to rescan the subset once to fill in correct leaf labels.
fn build_size2_tree_from_result(
    dataset: &Dataset,
    rows: &[usize],
    root: usize,
    child: usize,
    shape: i32,
) -> Tree {
    // Recompute the relevant counts to get correct leaf labels
    let fq = SubsetFQ::build(dataset, rows);
    let (p11,p01,p10,p00,n11,n01,n10,n00) = fq.pair_cells(root, child);
    let pos1 = fq.pos_single[root];
    let neg1 = fq.neg_single[root];
    let pos0 = fq.d_pos - pos1;
    let neg0 = fq.d_neg - neg1;

    if shape == 0 {
        // Shape A
        Tree::Node {
            feature: root,
            left: Box::new(Tree::Node {
                feature: child,
                left:  Box::new(majority_leaf(p00, n00)),
                right: Box::new(majority_leaf(p01, n01)),
            }),
            right: Box::new(majority_leaf(pos1, neg1)),
        }
    } else {
        // Shape B
        Tree::Node {
            feature: root,
            left: Box::new(majority_leaf(pos0, neg0)),
            right: Box::new(Tree::Node {
                feature: child,
                left:  Box::new(majority_leaf(p10, n10)),
                right: Box::new(majority_leaf(p11, n11)),
            }),
        }
    }
}

// ============================================================================
// CSV loading
// ============================================================================

fn read_csv(path: &str) -> Result<Dataset, Box<dyn Error>> {
    let mut rdr = ReaderBuilder::new().has_headers(true).from_path(path)?;
    let headers = rdr.headers()?.clone();
    let feature_count = headers.len() - 1;

    let mut rows_buf: Vec<Vec<u8>> = Vec::new();
    let mut labels   = Vec::new();

    for result in rdr.records() {
        let record = result?;
        let mut row = Vec::with_capacity(feature_count);
        for i in 0..feature_count {
            row.push(record[i].parse::<u8>()?);
        }
        rows_buf.push(row);
        labels.push(record[feature_count].parse::<u8>()?);
    }

    let n = labels.len();
    let mut col_features = vec![vec![0u8; n]; feature_count];
    for (r, row) in rows_buf.iter().enumerate() {
        for (fi, &v) in row.iter().enumerate() {
            col_features[fi][r] = v;
        }
    }

    Ok(Dataset { col_features, labels, n_rows: n, n_features: feature_count })
}

// ============================================================================
// Recursive solver
// ============================================================================

fn is_pure(labels: &[u8], rows: &[usize]) -> Option<u8> {
    let first = labels[rows[0]];
    if rows.iter().all(|&r| labels[r] == first) { Some(first) } else { None }
}

fn split_dataset(dataset: &Dataset, rows: &[usize], feature: usize)
    -> (Vec<usize>, Vec<usize>)
{
    let mut left  = Vec::new();
    let mut right = Vec::new();
    for &r in rows {
        if dataset.col_features[feature][r] == 0 { left.push(r); }
        else                                      { right.push(r); }
    }
    (left, right)
}

fn build_tree(
    dataset: &Dataset,
    rows: &[usize],
    size: usize,
    cache: &mut Cache,
) -> Option<Tree> {
    let mut sorted_rows = rows.to_vec();
    sorted_rows.sort_unstable();

    let key = (sorted_rows.clone(), size);
    if let Some(cached) = cache.get(&key) {
        return cached.clone();
    }

    let result = build_tree_inner(dataset, &sorted_rows, size, cache);
    cache.insert(key, result.clone());
    result
}

fn build_tree_inner(
    dataset: &Dataset,
    rows: &[usize],
    size: usize,
    cache: &mut Cache,
) -> Option<Tree> {
    if rows.is_empty() { return None; }

    if let Some(label) = is_pure(&dataset.labels, rows) {
        return Some(Tree::Leaf(label));
    }

    if size == 0 { return None; }

    // ------------------------------------------------------------------
    // Size-2 interception: GPU if |rows| >= GPU_MIN_SUBSET, else CPU.
    // Either way: build SubsetFQ once, check all (root,child,shape) in
    // O(F²) with O(1) lookups each.
    // ------------------------------------------------------------------
    if size == 2 {
        return solve_size2(dataset, rows);
    }

    for feature in 0..dataset.n_features {
        let (left_rows, right_rows) = split_dataset(dataset, rows, feature);
        if left_rows.is_empty() || right_rows.is_empty() { continue; }

        for left_size in 0..=size - 1 {
            let right_size = size - 1 - left_size;

            let left_tree = if left_size == 0 {
                is_pure(&dataset.labels, &left_rows).map(Tree::Leaf)
            } else {
                build_tree(dataset, &left_rows, left_size, cache)
            };
            if left_tree.is_none() { continue; }

            let right_tree = if right_size == 0 {
                is_pure(&dataset.labels, &right_rows).map(Tree::Leaf)
            } else {
                build_tree(dataset, &right_rows, right_size, cache)
            };
            if right_tree.is_none() { continue; }

            return Some(Tree::Node {
                feature,
                left:  Box::new(left_tree.unwrap()),
                right: Box::new(right_tree.unwrap()),
            });
        }
    }

    None
}

fn find_min_tree(dataset: &Dataset) -> Option<Tree> {
    let rows: Vec<usize> = (0..dataset.n_rows).collect();
    let mut cache: Cache = HashMap::new();

    for size in 0..50 {
        println!("Trying tree size {}", size);
        if let Some(tree) = build_tree(dataset, &rows, size, &mut cache) {
            println!("Found tree with size {}", size);
            return Some(tree);
        }
    }

    None
}

// ============================================================================
// Main
// ============================================================================

fn main() -> Result<(), Box<dyn Error>> {
    let mut problem_name = String::from("biomed_0.2_8.csv");
    if let Some(pos) = problem_name.find('_') {
        problem_name.insert_str(pos, "_bin");
    }
    println!("Modified problem name: {}", problem_name);

    let dataset = read_csv(&format!("./data/binary/sampled/{}", problem_name))?;

    println!("Dataset: {} rows, {} features", dataset.n_rows, dataset.n_features);

    // --- Initialize GPU ---
    // Build flat column-major array for GPU upload: [F * N]
    let f = dataset.n_features;
    let n = dataset.n_rows;
    let mut flat_col: Vec<u8> = vec![0u8; f * n];
    for fi in 0..f {
        for r in 0..n {
            flat_col[fi * n + r] = dataset.col_features[fi][r];
        }
    }

    let gpu_ok = unsafe {
        fq_gpu_init(
            flat_col.as_ptr(),
            dataset.labels.as_ptr(),
            f as i32,
            n as i32,
        )
    };

    if gpu_ok != 0 {
        eprintln!("Warning: GPU initialization failed, size-2 will use CPU only");
    } else {
        println!("GPU initialized ({} features × {} rows uploaded)", f, n);
    }

    // --- Solve ---
    let start   = std::time::Instant::now();
    let tree    = find_min_tree(&dataset);
    let elapsed = start.elapsed();

    match tree {
        Some(_) => println!("Tree found in {:.2?}", elapsed),
        None    => println!("No tree found after {:.2?}", elapsed),
    }

    // --- Cleanup ---
    unsafe { fq_gpu_destroy(); }

    Ok(())
}