use std::io::{self,BufRead};
use iso::HandIndexer;

fn main() {
    let indexers=[HandIndexer::new(&[2,3]), HandIndexer::new(&[2,4]),HandIndexer::new(&[2,5])];
    for line in io::stdin().lock().lines() {
        let cards:Vec<u8>=line.unwrap().split_whitespace().map(|s|s.parse().unwrap()).collect();
        assert!((5..=7).contains(&cards.len()));
        println!("{}",indexers[cards.len()-5].index_last(&cards));
    }
}
