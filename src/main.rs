//! MoveDaRig — Pure Rust + CUDA CLI for downloading weights and running zero-shot inference.

use movedarig::{
    download::{DEFAULT_HF_REPO, DEFAULT_MODELS_DIR, download_models},
    model::vjepa::DEFAULT_VJEPA_DIR,
    nocs::{
        model::{DEFAULT_CHECKPOINT_PATH, NocsModelConfig, NocsPoseNet},
        solver::SolverConfig,
        video::{
            DEFAULT_CASCADE_MIN_SOURCE_PX, DEFAULT_GOLDEN_IMG_SIZE, DEFAULT_GOLDEN_OUT_SIZE,
            VideoInferConfig, apply_wsp_script_to_model, infer_paired_sequence,
            load_motion_canonical, read_paired_frames, serialize_clip_predictions,
        },
        wsp::apply_wsp_to_checkpoint_file,
    },
};
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};
use tch::Device;

#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn print_usage() {
    println!(
        "MoveDaRig — Zero-shot rig-agnostic 3D skeletal motion recovery (Rust + CUDA)\n\n\
         Usage:\n\
           movedarig <subcommand> [options]\n\n\
         Subcommands:\n\
           download   Download inference weights from HuggingFace (Azreal42/MoveDaRig)\n\
                      [--dir DIR] [--repo OWNER/NAME] [--revision REV] [--include-base] [--force]\n\n\
           infer      Recover 3D skeletal motion from stereo or monocular video frames\n\
                      --canonical FILE --manifest FILE --output FILE\n\
                      [--checkpoint FILE] [--vjepa-dir DIR] [--backbone-dir DIR]\n\
                      [--img-size 512] [--out-size 128] [--bf16 | --fp32] [--cpu]\n\
                      [--monocular] [--monocular-view front|side]\n\
                      [--no-temporal] [--no-rts-smooth] [--no-auto-crop-zoom] [--no-local-roi]\n\
                      [--no-cascade] [--cascade-min-source-px 384] [--mono-cascade]\n\
                      [--wsp-script FILE] [--jp-rot-weight F] [--jp-pos-weight F] [--mono-sil-weight F]\n\
                      [--seamless-loop] [--extract-root-motion] [--fps 24.0] [--save-arrays]\n\n\
           apply-wsp  Apply a deterministic Weight-Space Programming JSON edit script\n\
                      --checkpoint FILE --script FILE --output FILE [--no-verify-sha256]"
    );
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("Missing value for {flag}"))
}

fn parse_num<T: std::str::FromStr>(val: &str, flag: &str) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    val.parse::<T>()
        .map_err(|e| format!("Invalid value '{val}' for {flag}: {e}"))
}

fn cmd_download(args: &[String]) -> Result<(), String> {
    let mut dir = PathBuf::from(DEFAULT_MODELS_DIR);
    let mut repo = DEFAULT_HF_REPO.to_owned();
    let mut revision = "main".to_owned();
    let mut include_base = false;
    let mut force = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--dir" => dir = PathBuf::from(next_val(args, &mut i, flag)?),
            "--repo" => repo = next_val(args, &mut i, flag)?.to_owned(),
            "--revision" => revision = next_val(args, &mut i, flag)?.to_owned(),
            "--include-base" => include_base = true,
            "--force" => force = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("Unknown download option: {other}")),
        }
        i += 1;
    }
    download_models(&repo, &revision, &dir, include_base, force)
}

fn cmd_apply_wsp(args: &[String]) -> Result<(), String> {
    let mut checkpoint: Option<PathBuf> = None;
    let mut script: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut verify_sha = true;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--checkpoint" => checkpoint = Some(PathBuf::from(next_val(args, &mut i, flag)?)),
            "--script" => script = Some(PathBuf::from(next_val(args, &mut i, flag)?)),
            "--output" => output = Some(PathBuf::from(next_val(args, &mut i, flag)?)),
            "--no-verify-sha256" => verify_sha = false,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("Unknown apply-wsp option: {other}")),
        }
        i += 1;
    }
    let ckpt = checkpoint.ok_or("apply-wsp requires --checkpoint <path>")?;
    let sc = script.ok_or("apply-wsp requires --script <path>")?;
    let out = output.ok_or("apply-wsp requires --output <path>")?;
    let rep = apply_wsp_to_checkpoint_file(&ckpt, &sc, &out, verify_sha)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rep).unwrap_or_else(|_| format!("{rep:?}"))
    );
    Ok(())
}

fn cmd_infer(args: &[String]) -> Result<(), String> {
    let mut checkpoint = PathBuf::from(DEFAULT_CHECKPOINT_PATH);
    let mut canonical: Option<PathBuf> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut wsp_script: Option<PathBuf> = None;
    let mut backbone_dir: Option<String> = None;
    let mut vjepa_dir = DEFAULT_VJEPA_DIR.to_owned();
    let mut img_size = DEFAULT_GOLDEN_IMG_SIZE;
    let mut out_size = DEFAULT_GOLDEN_OUT_SIZE;
    let mut bf16 = true;
    let mut force_cpu = false;
    let mut monocular = false;
    let mut monocular_view = "front".to_owned();
    let mut temporal = true;
    let mut rts_smooth = true;
    let mut auto_crop_zoom = true;
    let mut local_roi = true;
    let mut cascade = true;
    let mut cascade_min_source_px = DEFAULT_CASCADE_MIN_SOURCE_PX;
    let mut mono_cascade = false;
    let mut jp_rot_weight: Option<f64> = None;
    let mut jp_pos_weight: Option<f64> = None;
    let mut mono_sil_weight: Option<f64> = None;
    let mut seamless_loop = false;
    let mut extract_root_motion = false;
    let mut fps = 24.0;
    let mut save_arrays = false;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--checkpoint" => checkpoint = PathBuf::from(next_val(args, &mut i, flag)?),
            "--canonical" => canonical = Some(PathBuf::from(next_val(args, &mut i, flag)?)),
            "--manifest" => manifest = Some(PathBuf::from(next_val(args, &mut i, flag)?)),
            "--output" => output = Some(PathBuf::from(next_val(args, &mut i, flag)?)),
            "--wsp-script" => wsp_script = Some(PathBuf::from(next_val(args, &mut i, flag)?)),
            "--backbone-dir" => backbone_dir = Some(next_val(args, &mut i, flag)?.to_owned()),
            "--vjepa-dir" => vjepa_dir = next_val(args, &mut i, flag)?.to_owned(),
            "--img-size" => img_size = parse_num(next_val(args, &mut i, flag)?, flag)?,
            "--out-size" => out_size = parse_num(next_val(args, &mut i, flag)?, flag)?,
            "--bf16" => bf16 = true,
            "--fp32" => bf16 = false,
            "--cpu" => force_cpu = true,
            "--monocular" => monocular = true,
            "--monocular-view" => monocular_view = next_val(args, &mut i, flag)?.to_owned(),
            "--no-temporal" => temporal = false,
            "--no-rts-smooth" => rts_smooth = false,
            "--no-auto-crop-zoom" => auto_crop_zoom = false,
            "--no-local-roi" => local_roi = false,
            "--no-cascade" => cascade = false,
            "--cascade-min-source-px" => {
                cascade_min_source_px = parse_num(next_val(args, &mut i, flag)?, flag)?
            }
            "--mono-cascade" => mono_cascade = true,
            "--jp-rot-weight" => {
                jp_rot_weight = Some(parse_num(next_val(args, &mut i, flag)?, flag)?)
            }
            "--jp-pos-weight" => {
                jp_pos_weight = Some(parse_num(next_val(args, &mut i, flag)?, flag)?)
            }
            "--mono-sil-weight" => {
                mono_sil_weight = Some(parse_num(next_val(args, &mut i, flag)?, flag)?)
            }
            "--seamless-loop" => seamless_loop = true,
            "--extract-root-motion" => extract_root_motion = true,
            "--fps" => fps = parse_num(next_val(args, &mut i, flag)?, flag)?,
            "--save-arrays" => save_arrays = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("Unknown infer option: {other}")),
        }
        i += 1;
    }

    let can_path = canonical.ok_or("infer requires --canonical <canonical.json>")?;
    let man_path = manifest.ok_or("infer requires --manifest <observations.json>")?;
    let out_path = output.ok_or("infer requires --output <predictions.json>")?;

    if !checkpoint.is_file() {
        return Err(format!(
            "Checkpoint not found at {}. Run `movedarig download` first or pass --checkpoint <path>.",
            checkpoint.display()
        ));
    }

    let device = if !force_cpu && tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        Device::Cpu
    };

    let m_cfg = NocsModelConfig {
        backbone_dir,
        vjepa_dir,
        img_size,
        out_size,
        bf16: bf16 && device.is_cuda(),
        fused_kernels: device.is_cuda(),
        use_cuda_graph: false,
        ..NocsModelConfig::default()
    };
    let mut model = NocsPoseNet::from_safetensors(&checkpoint, m_cfg, device)?;
    model.eval();

    if let Some(ref sc) = wsp_script {
        let rep = apply_wsp_script_to_model(&mut model, sc, false)?;
        eprintln!(
            "[WSP] Applied {}: edited={} params ({:.5}%), sha={}...",
            rep.script_name,
            rep.edited_params,
            rep.edited_fraction * 100.0,
            &rep.result_sha256[..16.min(rep.result_sha256.len())]
        );
    }

    let has_jp = model.joint_prior.is_some();
    let solver_cfg = SolverConfig {
        reg_nonroot: if monocular { 2.0 } else { 0.35 },
        reg_unobserved: if monocular { 10.0 } else { 3.0 },
        weight_2d: 10.0,
        weight_3d: if monocular { 0.10 } else { 0.0 },
        silhouette_lm_weight: if monocular { 20.0 } else { 40.0 },
        temporal_weight: if monocular { 15.0 } else { 4.0 },
        rts_smooth,
        mono_centered_depth: monocular,
        mono_ray_space_2d: monocular,
        mono_global_depth_weight: 0.02,
        mono_silhouette_weight: mono_sil_weight.unwrap_or(if monocular { 0.4 } else { 0.0 }),
        joint_prior_rot_weight: jp_rot_weight.unwrap_or(if has_jp { 4.0 } else { 0.0 }),
        joint_prior_pos_weight: jp_pos_weight.unwrap_or(if has_jp { 1.5 } else { 0.0 }),
        mono_aniso_tau: if monocular { 0.40 } else { 0.0 },
        ..SolverConfig::default()
    };

    let v_cfg = VideoInferConfig {
        monocular,
        monocular_view,
        temporal,
        solver_cfg,
        auto_crop_zoom,
        local_roi_refine: local_roi,
        cascade_refine: cascade,
        cascade_min_source_px,
        mono_cascade_refine: mono_cascade,
        seamless_loop,
        extract_root_motion,
        fps,
        ..VideoInferConfig::default()
    };

    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p).map_err(|e| format!("create dir {}: {e}", p.display()))?;
        }
    }

    let can = load_motion_canonical(&can_path, img_size, out_size, device)?;
    let img_root = man_path.parent().unwrap_or_else(|| Path::new("."));
    let frames = read_paired_frames(&man_path, img_root)?;
    let res = infer_paired_sequence(&mut model, &can, &frames, &v_cfg, device)?;

    let full_val = serialize_clip_predictions(&can, &frames, &res, save_arrays);
    let summary_val = serialize_clip_predictions(&can, &frames, &res, false);
    let json_text = serde_json::to_string_pretty(&full_val)
        .map_err(|e| format!("serialize predictions: {e}"))?;
    std::fs::write(&out_path, json_text)
        .map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&summary_val).unwrap_or_default()
    );
    Ok(())
}

fn run() -> Result<(), String> {
    tch::set_num_threads(1);
    tch::set_num_interop_threads(1);
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }
    match args[0].as_str() {
        "download" => cmd_download(&args[1..]),
        "infer" => cmd_infer(&args[1..]),
        "apply-wsp" => cmd_apply_wsp(&args[1..]),
        other => Err(format!(
            "Unknown subcommand '{other}'. Expected: download, infer, or apply-wsp."
        )),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
