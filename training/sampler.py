"""Condition standard SONIC adaptive sampling on frozen SMPL failure results, only for training."""

import torch


def install(libcls, failed):
    prevseq = libcls.update_adaptive_sampling_motion_sequences
    prevactive = libcls.update_adaptive_sampling_probabilities
    prevdraw = libcls.sample_motion_ids_and_time_steps

    def bank(self):
        prevseq(self)
        if not hasattr(self, "focus_steps"):
            # The original library retains its ordering, adaptive statistics and time bins.
            hit = [failed.get(str(k), 0) for k in self._motion_data_keys]
            assert sum(x > 0 for x in hit) == len(failed) > 0
            self.focus_steps = torch.tensor(hit, dtype=torch.long, device=self._device)
            self.focus_stats = torch.zeros(4, dtype=torch.long, device=self._device)
        mask = self.focus_steps > 0
        assert mask.any() and not mask.all()
        p = self._sampling_prob
        # Ensure a diverse pool of active failures at each reload, also keep broad coverage.
        self._sampling_prob = 0.7 * p + 0.3 * mask.to(p.dtype) / mask.sum()
        self._sampling_prob /= self._sampling_prob.sum()
        print(
            "FOCUS_BANK",
            len(failed),
            len(mask),
            "mass",
            self._sampling_prob[mask].sum().item(),
            flush=True,
        )

    def active(self):
        prevactive(self)
        if not hasattr(self, "focus_steps"):
            return
        bins = self.adp_samp_bins[self.adp_samp_active_motion_bins, 0]
        mask = self.focus_steps[bins] > 0
        p = self.adp_sampling_active_prob
        # Match the two group masses without flattening the within-group online difficulty.
        masses = torch.stack([p[~mask].sum(), p[mask].sum()])
        weights = p.new_tensor([0.45, 0.55]) / masses.clamp_min(1e-12)
        p.mul_(torch.where(mask, weights[1], weights[0]))
        p.div_(p.sum().clamp_min(1e-12))

    def sample(self, n):
        ids, t = prevdraw(self, n)
        fail = self.focus_steps[self._curr_motion_ids[ids.long()]]
        flag = fail > 0
        # Half the hard resets start 0.4 to 1.6 s before first loss of control.
        # 1/4 start at frame zero, 1/4 retain normal in-clip sampling.
        u = torch.rand(n, device=t.device)
        pre = (fail - 1 - torch.randint(20, 81, (n,), device=t.device)).clamp_min(0)
        pre = torch.minimum(pre, (self._motion_num_frames[ids.long()] - 2).clamp_min(0))
        t = torch.where(
            flag & (u < 0.5),
            pre.to(t.dtype),
            torch.where(flag & (u < 0.75), torch.zeros_like(t), t),
        )
        self.focus_stats[0] += n
        self.focus_stats[1] += flag.sum()
        self.focus_stats[2] += (flag & (u < 0.5)).sum()
        self.focus_stats[3] += (flag & (t == 0)).sum()
        return ids, t

    libcls.update_adaptive_sampling_motion_sequences = bank
    libcls.update_adaptive_sampling_probabilities = active
    libcls.sample_motion_ids_and_time_steps = sample
