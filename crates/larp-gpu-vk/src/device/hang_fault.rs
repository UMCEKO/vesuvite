use super::*;

impl VkDevice {
    pub(super) fn describe_va(&self, va: u64) -> crate::diag::VaVerdict {
        let mut live = self
            .live_va
            .get()
            .and_then(|w| w.upgrade())
            .map_or(
                crate::diag::LiveNeighbors {
                    hit: None,
                    below: None,
                    above: None,
                    busy: true,
                },
                |store| store.va_neighbors(va),
            );
        if live.hit.is_none() {
            live.hit = self
                .live_descriptors
                .get()
                .and_then(|w| w.upgrade())
                .and_then(|d| d.live_va_hit(va));
        }
        let tombs = self.va_tombs.snapshot();
        crate::diag::resolve_va(va, &live, &tombs)
    }

    pub(super) fn dump_device_fault_info(&self, fault: &ash::ext::device_fault::Device) {
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let res = unsafe {
            (fault.fp().get_device_fault_info_ext)(
                fault.device(),
                &mut counts,
                std::ptr::null_mut(),
            )
        };
        if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
            tracing::error!(result = ?res, "vkGetDeviceFaultInfoEXT count query failed");
            return;
        }
        let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let mut binary = vec![0u8; counts.vendor_binary_size as usize];
        let mut info = vk::DeviceFaultInfoEXT::default();
        if !addrs.is_empty() {
            info.p_address_infos = addrs.as_mut_ptr();
        }
        if !vendors.is_empty() {
            info.p_vendor_infos = vendors.as_mut_ptr();
        }
        if !binary.is_empty() {
            info.p_vendor_binary_data = binary.as_mut_ptr().cast();
        }
        let res2 = unsafe {
            (fault.fp().get_device_fault_info_ext)(fault.device(), &mut counts, &mut info)
        };
        if res2 != vk::Result::SUCCESS && res2 != vk::Result::INCOMPLETE {
            tracing::error!(result = ?res2, "vkGetDeviceFaultInfoEXT query failed");
            return;
        }
        let desc = info
            .description_as_c_str()
            .ok()
            .and_then(|s| s.to_str().ok())
            .unwrap_or("<non-utf8>");
        tracing::error!(
            description = %desc,
            address_count = counts.address_info_count,
            vendor_count = counts.vendor_info_count,
            vendor_binary_bytes = counts.vendor_binary_size,
            "vk EXT_device_fault summary"
        );
        for v in &vendors[..(counts.vendor_info_count as usize).min(vendors.len())] {
            let vdesc = v
                .description_as_c_str()
                .ok()
                .and_then(|s| s.to_str().ok())
                .unwrap_or("<non-utf8>");
            tracing::error!(
                description = %vdesc,
                vendor_fault_code = v.vendor_fault_code,
                vendor_fault_data = v.vendor_fault_data,
                "vk EXT_device_fault vendor info"
            );
        }
        let raw_addrs: Vec<(i32, u64, u64)> = addrs[..(counts.address_info_count as usize).min(addrs.len())]
            .iter()
            .map(|a| (a.address_type.as_raw(), a.reported_address, a.address_precision))
            .collect();
        let summary = crate::diag::summarize_fault_addresses(&raw_addrs);
        if summary.ip_unknown_count > 0 {
            let samples: Vec<String> = summary.ip_unknown_sample[..summary.ip_unknown_sample_len as usize]
                .iter()
                .map(|a| format!("{a:#x}"))
                .collect();
            tracing::error!(
                address_type = ?vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_UNKNOWN,
                count = summary.ip_unknown_count,
                samples = %samples.join(","),
                "vk EXT_device_fault address (deduplicated)"
            );
        }
        for &(ty_raw, masked_addr, precision, count) in &summary.others {
            let verdict = self.describe_va(masked_addr);
            tracing::error!(
                address_type = ?vk::DeviceFaultAddressTypeEXT::from_raw(ty_raw),
                addr = format_args!("{masked_addr:#x}"),
                precision,
                count,
                verdict = %verdict,
                "vk EXT_device_fault address"
            );
        }
    }
}
