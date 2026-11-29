//! Compare shared rank prep against the previous host-rank path using captured model masks.
#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use neb_engines::table::Table;
    use neb_gpuminer::metal_scanner::MetalScanner;
    use neb_pow::shares::{Arch, Model, load_datasets};
    use std::{fs, path::Path};

    let args: Vec<_> = std::env::args().collect();
    if args.len() != 6 {
        return Err("usage: metal_rank_source DATASET KEPLER_DIR TESS_DIR BLOCKS PHASE".into());
    }
    let expected = blake3::Hash::from_hex("790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72")
        .map_err(|e| e.to_string())?;
    let set = load_datasets(Path::new(&args[1]), Some(expected.as_bytes()))?;
    let blocks = args[4].parse::<usize>().map_err(|e| e.to_string())?;
    let phase = args[5].parse::<usize>().map_err(|e| e.to_string())?;
    println!("slot,block,first,arm,live,ns,retained_bytes");
    for slot in [phase % 2, 1 - phase % 2] {
        let dir = Path::new(&args[2 + slot]);
        let packed = fs::read(dir.join(format!("slot-{slot}.bin"))).map_err(|e| e.to_string())?;
        let model = Model::from_packed(Arch::Kep1, &packed)?;
        let hash = fs::read_to_string(dir.join(format!("slot-{slot}.hash"))).map_err(|e| e.to_string())?;
        if blake3::Hash::from(model.weights_hash()).to_hex().as_str() != hash.trim() {
            return Err("model snapshot hash mismatch".into());
        }
        let table = Table::build(&model, &*set[slot], 2, Vec::new())?;
        MetalScanner::replay_rank_prep(table.live_rows(), slot, blocks, phase + slot)?;
    }
    Ok(())
}
