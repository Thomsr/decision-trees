use csv::ReaderBuilder;
use std::error::Error;

#[derive(Clone)]
struct Dataset {
    features: Vec<Vec<u8>>, // rows x features
    labels: Vec<u8>,
}

#[derive(Debug)]
enum Tree {
    Leaf(u8),
    Node {
        feature: usize,
        left: Box<Tree>,
        right: Box<Tree>,
    },
}

fn read_csv(path: &str) -> Result<Dataset, Box<dyn Error>> {
    let mut rdr = ReaderBuilder::new().has_headers(true).from_path(path)?;

    let headers = rdr.headers()?.clone();
    let feature_count = headers.len() - 1;

    let mut features = Vec::new();
    let mut labels = Vec::new();

    for result in rdr.records() {
        let record = result?;
        let mut row = Vec::with_capacity(feature_count);

        for i in 0..feature_count {
            row.push(record[i].parse::<u8>()?);
        }

        features.push(row);
        labels.push(record[feature_count].parse::<u8>()?);
    }

    Ok(Dataset { features, labels })
}

fn is_pure(labels: &[u8], rows: &[usize]) -> Option<u8> {
    let first = labels[rows[0]];
    if rows.iter().all(|&r| labels[r] == first) {
        Some(first)
    } else {
        None
    }
}

fn split_dataset(
    dataset: &Dataset,
    rows: &[usize],
    feature: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut left = Vec::new();
    let mut right = Vec::new();

    for &r in rows {
        if dataset.features[r][feature] == 0 {
            left.push(r);
        } else {
            right.push(r);
        }
    }

    (left, right)
}

fn build_tree(
    dataset: &Dataset,
    rows: &[usize],
    size: usize,
) -> Option<Tree> {
    if rows.is_empty() {
        return None;
    }

    if let Some(label) = is_pure(&dataset.labels, rows) {
        return Some(Tree::Leaf(label));
    }

    if size == 0 {
        return None;
    }

    let feature_count = dataset.features[0].len();

    for feature in 0..feature_count {
        let (left_rows, right_rows) = split_dataset(dataset, rows, feature);

        for left_size in 0..=size - 1 {
            let right_size = size - 1 - left_size;

            let left_tree = if left_size == 0 {
                if left_rows.is_empty() {
                    None
                } else {
                    is_pure(&dataset.labels, &left_rows).map(Tree::Leaf)
                }
            } else {
                build_tree(dataset, &left_rows, left_size)
            };

            if left_tree.is_none() {
                continue;
            }

            let right_tree = if right_size == 0 {
                if right_rows.is_empty() {
                    None
                } else {
                    is_pure(&dataset.labels, &right_rows).map(Tree::Leaf)
                }
            } else {
                build_tree(dataset, &right_rows, right_size)
            };

            if right_tree.is_none() {
                continue;
            }

            return Some(Tree::Node {
                feature,
                left: Box::new(left_tree.unwrap()),
                right: Box::new(right_tree.unwrap()),
            });
        }
    }

    None
}

fn find_min_tree(dataset: &Dataset) -> Option<Tree> {
    let rows: Vec<usize> = (0..dataset.labels.len()).collect();

    for size in 0..50 {
        println!("Trying tree size {}", size);
        if let Some(tree) = build_tree(dataset, &rows, size) {
            println!("Found tree with size {}", size);
            return Some(tree);
        }
    }

    None
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut problem_name = String::from("biomed_0.2_8.csv");
    if let Some(pos) = problem_name.find('_') {
        problem_name.insert_str(pos, "_bin");
    }
    println!("Modified problem name: {}", problem_name);

    let dataset = read_csv(&format!("./data/binary/sampled/{}", problem_name))?;
    let tree = find_min_tree(&dataset);

    match tree {
        Some(_) => println!("Tree found"),
        None => println!("No tree found"),
    }

    Ok(())
}