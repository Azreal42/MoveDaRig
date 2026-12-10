//! Parameter container with cached BF16 projections and fused QKV packing.

use std::{collections::BTreeMap, path::Path};
use tch::{Device, Kind, Tensor};

pub struct Weights(
    pub BTreeMap<String, Tensor>,
    std::sync::Mutex<BTreeMap<String, (i64, Tensor)>>,
    std::sync::Mutex<BTreeMap<String, ([i64; 5], Tensor, Tensor)>>,
);

pub fn linear_names(names: &mut Vec<String>, name: &str, bias: bool) {
    names.push(format!("{name}.weight"));
    if bias {
        names.push(format!("{name}.bias"));
    }
}

impl Weights {
    pub fn new(values: BTreeMap<String, Tensor>) -> Self {
        Self(
            values,
            std::sync::Mutex::new(BTreeMap::new()),
            std::sync::Mutex::new(BTreeMap::new()),
        )
    }

    pub fn load(path: &Path, prefix: &str, device: Device) -> Result<Self, String> {
        let mut values = BTreeMap::new();
        for (name, tensor) in Tensor::read_safetensors(path).map_err(|e| e.to_string())? {
            if let Some(name) = name.strip_prefix(prefix) {
                if tensor.kind() != Kind::Float {
                    return Err(format!("FP32 master weight required: {name}"));
                }
                values.insert(name.to_owned(), tensor.to_device(device));
            }
        }
        if values.is_empty() {
            return Err(format!("No weights found with prefix {prefix:?}"));
        }
        Ok(Self::new(values))
    }

    pub fn get(&self, name: &str) -> &Tensor {
        &self.0[name]
    }

    pub fn linear(&self, x: &Tensor, name: &str, bf16: bool) -> Tensor {
        let weight_name = format!("{name}.weight");
        let bias_name = format!("{name}.bias");
        let w = self.get(&weight_name);
        let b = self.0.get(&bias_name);
        if bf16 {
            let input = if x.kind() == Kind::BFloat16 {
                x.shallow_clone()
            } else {
                x.to_kind(Kind::BFloat16)
            };
            input.linear(
                &self.bf16(&weight_name, w),
                b.map(|v| self.bf16(&bias_name, v)).as_ref(),
            )
        } else {
            x.linear(w, b)
        }
    }

    pub fn bf16_cached(&self, name: &str) -> Tensor {
        self.bf16(name, self.get(name))
    }

    fn bf16(&self, name: &str, value: &Tensor) -> Tensor {
        let version = value.internal_version();
        let mut cache = self.1.lock().expect("projection cache");
        let entry = cache
            .entry(name.into())
            .or_insert_with(|| (version, value.to_kind(Kind::BFloat16)));
        if entry.0 != version {
            *entry = (version, value.to_kind(Kind::BFloat16));
        }
        entry.1.shallow_clone()
    }

    pub fn qkv_raw(&self, x: &Tensor, prefix: &str, bf16: bool) -> Tensor {
        let wq = self.get(&format!("{prefix}.q_proj.weight"));
        let wk = self.get(&format!("{prefix}.k_proj.weight"));
        let wv = self.get(&format!("{prefix}.v_proj.weight"));
        let bq = self.get(&format!("{prefix}.q_proj.bias"));
        let bv = self.get(&format!("{prefix}.v_proj.bias"));
        let pack = || {
            let zero_bk = Tensor::zeros([wq.size()[0]], (wq.kind(), wq.device()));
            let w_cat = Tensor::cat(&[wq, wk, wv], 0);
            let b_cat = Tensor::cat(&[bq, &zero_bk, bv], 0);
            if bf16 {
                (w_cat.to_kind(Kind::BFloat16), b_cat.to_kind(Kind::BFloat16))
            } else {
                (w_cat, b_cat)
            }
        };
        let versions = [
            wq.internal_version(),
            wk.internal_version(),
            wv.internal_version(),
            bq.internal_version(),
            bv.internal_version(),
        ];
        let key = format!("{prefix}:{}", if bf16 { "bf16" } else { "f32" });
        let mut cache = self.2.lock().expect("QKV cache");
        let entry = cache.entry(key).or_insert_with(|| {
            let (w, b) = pack();
            (versions, w, b)
        });
        if entry.0 != versions {
            let (w, b) = pack();
            *entry = (versions, w, b);
        }
        let (w_qkv, b_qkv) = (entry.1.shallow_clone(), entry.2.shallow_clone());
        let input = if bf16 && x.kind() != Kind::BFloat16 {
            x.to_kind(Kind::BFloat16)
        } else {
            x.shallow_clone()
        };
        input.linear(&w_qkv, Some(&b_qkv))
    }

    pub fn qkv(&self, x: &Tensor, prefix: &str, bf16: bool) -> (Tensor, Tensor, Tensor) {
        let projected = self.qkv_raw(x, prefix, bf16);
        let mut parts = projected.chunk(3, -1).into_iter();
        (
            parts.next().unwrap(),
            parts.next().unwrap(),
            parts.next().unwrap(),
        )
    }

    pub fn invalidate_caches(&self) {
        self.1.lock().expect("projection cache").clear();
        self.2.lock().expect("QKV cache").clear();
    }

    pub fn norm(&self, x: &Tensor, name: &str, eps: f64) -> Tensor {
        let w = self.get(&format!("{name}.weight"));
        x.layer_norm(
            w.size(),
            Some(w),
            Some(self.get(&format!("{name}.bias"))),
            eps,
            true,
        )
    }

    pub fn mlp(&self, x: &Tensor, name: &str, centered: bool) -> Tensor {
        self.mlp_precision_fused(x, name, centered, false, false)
    }

    pub fn mlp_precision(&self, x: &Tensor, name: &str, centered: bool, bf16: bool) -> Tensor {
        self.mlp_precision_fused(x, name, centered, bf16, false)
    }

    pub fn mlp_precision_fused(
        &self,
        x: &Tensor,
        name: &str,
        centered: bool,
        bf16: bool,
        fused: bool,
    ) -> Tensor {
        let pre = self.linear(x, &format!("{name}.0"), bf16);
        let hidden = if centered
            && fused
            && pre.device().is_cuda()
            && (pre.kind() == Kind::Float || pre.kind() == Kind::BFloat16)
            && pre.size().last().copied().unwrap_or(0) <= 512
        {
            crate::kernels::centered_gelu(&pre).expect("fused centered_gelu launch")
        } else {
            let activated = pre.gelu("none");
            if centered {
                let mean = activated.mean_dim(-1, true, Kind::Float);
                if bf16 {
                    (&activated - mean.to_kind(Kind::BFloat16)).to_kind(Kind::BFloat16)
                } else {
                    &activated - mean
                }
            } else {
                activated
            }
        };
        self.linear(&hidden, &format!("{name}.2"), bf16)
    }

    pub fn check(&self, name: &str, shape: &[i64]) -> Result<(), String> {
        match self.0.get(name) {
            Some(t) if t.size() == shape => Ok(()),
            Some(t) => Err(format!("{name}: expected {shape:?}, got {:?}", t.size())),
            None => Err(format!("Missing parameter {name}")),
        }
    }

    pub fn check_linear(
        &self,
        name: &str,
        inputs: i64,
        outputs: i64,
        bias: bool,
    ) -> Result<(), String> {
        self.check(&format!("{name}.weight"), &[outputs, inputs])?;
        if bias {
            self.check(&format!("{name}.bias"), &[outputs])?;
        }
        Ok(())
    }

    pub fn check_norm(&self, name: &str, channels: i64) -> Result<(), String> {
        self.check(&format!("{name}.weight"), &[channels])?;
        self.check(&format!("{name}.bias"), &[channels])
    }
}
