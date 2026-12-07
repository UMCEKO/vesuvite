//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn abi(&self) -> larp_gpu_abi::SamplerDesc {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        larp_gpu_abi::SamplerDesc {
            filter: reduction << 7 | filter,
            address_u: self.address[0],
            address_v: self.address[1],
            address_w: self.address[2],
            mip_lod_bias: self.bias,
            max_anisotropy: if aniso { self.anisotropy.clamp(1, 16) } else { 1 },
            comparison_func: self.compare.max(1),
            border_color: self.border,
            min_lod: self.min_lod,
            max_lod: if self.mip == 0 { self.min_lod } else { self.max_lod },
        }
    }

    #[cfg(windows)]
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let s = self.abi();
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER(s.filter as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address_u as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address_v as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address_w as i32),
            MipLODBias: s.mip_lod_bias,
            MaxAnisotropy: s.max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison_func as i32),
            BorderColor: s.border_color,
            MinLOD: s.min_lod,
            MaxLOD: s.max_lod,
        }
    }
}

fn decode_fields(words: &[u32; 27]) -> Fields {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
}

#[cfg(windows)]
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    decode_fields(words).host()
}

#[cfg(target_os = "linux")]
pub(crate) fn console(words: &[u32; 27]) -> larp_gpu_abi::SamplerDesc {
    decode_fields(words).abi()
}
