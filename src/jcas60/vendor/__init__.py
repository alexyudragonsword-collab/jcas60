"""Verifiable copies of what jcas60 takes from its three upstreams.

A copy, not a fork: every file here carries an attribution header (repo, full
SHA, upstream path) and ``tools/vendor_check.py --strict`` re-derives its
relation to that commit on every CI run.  Only the files this library reads,
and what they import, are copied; code outside this tree imports them through
``jcas60.vendor...`` and edits nothing in it.

Pins
----
* ``spec_sources/`` -- spec_sources @ ``f25d122f574332bd410bf0d0b186353ac6929227``:
  the reader and six tables (``ieee80211`` -- the Golay sequences, the CEF
  layout, the EDMG SC numbers and PPDU lengths, the DMG timing; ``regulatory``
  -- 47 CFR 15.255, the communication limits and the radar tiers;
  ``frontend60`` -- the 60 GHz radar chip's figures and the TX-RX isolation;
  ``radar_targets`` -- the pedestrian RCS; ``atmosphere`` -- the oxygen
  attenuation, with a point at 60.48 GHz).  ``ieee80211`` also holds the
  802.11bf entries of spec_sources#54 and #57 (sensing types, scheduling,
  the monostatic, bistatic and multistatic PPDUs, bandwidth, the TRN
  fields), which ``jcas60.bf`` checks the sensing frame against.  Since this
  pin ``dmg.golay_sequences`` holds the final standard's 128 / 64 pairs (the
  earlier ones were a 2010 draft's; spec_sources#57) and the length-32 pair,
  unverified, is a separate entry this library does not read.  With
  spec_sources#59 the pin also holds two measured 60 GHz compression curves and
  a second radar chip's datasheet figures (``rx60.*``), the length-256 / 512
  Golay pairs (``edmg.golay_sequences_long``), the bistatic BRP exchange's
  fields, and BRPIFS corrected from 20 to 44 us; one commit later (this pin)
  ``regulatory`` also holds how a radar's occupied bandwidth is measured
  (47 CFR 2.1049, FCC 23-35 para. 62), which this library does not read yet.
  With spec_sources#66 (this pin) ``frontend60`` also holds 60 GHz array
  figures -- element gains, element coupling magnitudes, phase shifters, and
  the two knees fitted for fmcw_radar#65 -- not read yet either.
  With spec_sources#80 (this pin) ``radar_targets`` also holds what was found
  on a person as a radar target (the whole body's RCS at 24 / 28 / 77 GHz, the
  head / torso / legs split, how far a walking person spreads in range, the
  limbs' speed against the torso, the fluctuation's spread) and on moving
  clutter (a ceiling fan's tip-speed limits, wind-blown vegetation), and a
  sixth table is copied: ``materials`` -- ITU-R P.2040's building-material
  parameters, the 60 GHz reflection loss of a smooth half-space derived from
  them, and the TGad channel model's measured reflection losses.  Milestone
  2's steps 2-4 read them; until then ``tests/test_vendor.py`` does (it
  recomputes the derived entries).
  Every number about the outside world enters here (law 1).

* ``mmw60/`` -- mmw60_trx @ ``4a52a1b947bdb34980d6cb3ab736b9d6c3586548`` (its main after mmw60_trx#108, not a tag:
  the x10 LO's profile re-exported at pll_simulator ``2699caa`` -- the same 510 frequencies, L(f) lower by up to
  0.21 dB between 1 kHz and 100 MHz, within 0.004 dB above; -98.52 -> -98.71 dBc/Hz at the 1 MHz the table quotes.
  Against the pin before, 9453f75 (its tag v0.4.0): three of the seven files changed -- that profile; its table in
  the cite and note of five entries nothing here reads; its comparison table as printed in 24 lines, the row read
  here being the same line.  The ``ay/preamble.py`` of mmw60_trx#89 and the carrier-offset residual of mmw60_trx#97
  are in it.  The profile is pinned together with fmcw_radar's copy of it, below: one file for every row, law 2):

  - ``ay/golay.py`` (the Golay recursion; numpy only),
  - ``ay/preamble.py`` (the standard single-carrier training field: Gu512 /
    Gv512 from Ga128 / Gb128, the CEF, its cyclic prefix, the pi/2 rotation;
    numpy and ``golay.py`` only, the spec_sources entries are its arguments),
  - ``data/spec/survey.yaml`` (its own table: the SC pulse and the converter
    model are read from it by key; since this pin also what its ay SC
    receiver's carrier-offset estimate leaves against SNR,
    ``derived.ay_sc_cfo_residual_hz``, and the training field that estimate is
    made on, ``assumed.ay_preamble``),
  - ``examples/expected/04_comparison_table.txt`` (its comparison table as
    printed: the ay_sc row's rate is read from it, one line of the file --
    ``regulatory.COMM_RATE_ROW``, which must match that line and no other),
  - ``data/clock_profiles/pllsim_wu19_x10_60p48g_floor150.yaml`` (its x10 LO's
    phase-noise profile: the one fmcw_radar's ``radar_60g_x10lo.yaml`` reads,
    and the LO of every row of the table, ``frontend.LO``),
  - ``arraytx/geometry.py``, ``arraytx/beam.py`` (array_tx's array geometry and
    beam functions as mmw60_trx vendors them, at array_tx @ ``286609e``: their
    headers keep both attributions; numpy only, and each other.  The transmit
    array of ``jcas60.arrays`` is built on them: the geometry, the array factor,
    the element-by-element steering and the far-field sum).

  mmw60_trx's own array link (``arraylink.py``, ``frontend/array60.py``) is NOT
  copied: it stands on ``Frontend60`` and the whole of wifitrx.

  ``ay/training.py`` is NOT copied: it builds the OFDM-rate EDMG-STF / EDMG-CEF,
  and it imports mmw60's ``spec`` shim (its local table plus a second, older
  copy of spec_sources).  ``Frontend60`` is not copied either (milestone 0's
  boundary: the same numbers, not the same object).

* ``fmcw_radar/`` -- fmcw_radar @ ``bcfbe9627e7238d93373af0681a4b7afa26ec03c`` (0.2.49,
  fmcw_radar#76: ``engine.statistical.scene_cfar(cfg)`` called alone reads the same LO spectrum as the report -- the
  part that changes from chirp to chirp -- so the SNRs this library's counts are run at are the report's own again;
  none of the modules copied here changes, and the reports do not either.  0.2.48,
  fmcw_radar#74: its vendored copy of mmw60_trx's x10 LO profile is the re-exported one, the file at mmw60_trx
  ``4a52a1b`` word for word -- the pin above; and 0.2.47: the phase-noise floor of a cell of the map counts only the
  part of the LO's noise that changes from chirp to chirp, the quantisation that repeats on every ramp being a
  pattern in the target's row and not a floor -- row A's report reads 6 to 9 dB lower there.  None of the seven
  modules copied here changes in either; the reports and its example 00 do.  0.2.46:
  its LO spectrum is the loop's continuous-time output at every offset, and on
  a foreign noise file -- row A's case, mmw60_trx's x10 LO -- the chirp
  generator's two quantisation terms are added over the file's whole grid, not
  up to half the reference rate; none of the seven modules copied here changes,
  the reports and its example 00 do.  0.2.45,
  jcas60#49: since 0.2.44 the CA-CFAR's detection probability is the decision
  form itself -- ``processing/cfarstats.py`` gains ``CfarForm`` and
  ``cfar_form_2d``, ``cfar_statistics_2d`` returns nine ``form_*`` keys beside the
  old ones, ``cfar_pd`` / ``cfar_snr_for_pd`` read them, and ``cfar_pd_steady``
  is gone; the first-order form it replaces dropped the beat of the training
  cells' noise against the target's leak there and was always on the low side.
  Every Pd-0.9 figure read through it moves: row A's report (12.24 -> 12.03 dB)
  and the ay rows' own need.  0.2.45 makes a very strong target's Pd exactly 1.
  The copy below is the new text, verbatim; the other six modules are the same
  text as before.  This library's own sums of example 04 sections 8-12 go
  through the same ``CfarForm`` since 2026-12-24 (``budget.cfar_pd_fields``,
  ``body.Cells``); ``budget.cfar_pd_on_a_steady_level`` is the first-order form
  still, kept for example 01's sync study alone (cairn/scene.md).  0.2.42,
  fmcw_radar#58: every row of a report's ``targets`` gains ``cfar`` -- what the
  map's CA-CFAR makes of that target with the whole list on the map, at any
  carrier phase and at the phases the list's ranges give -- and
  ``grid_loss_db``; ``processing/cfarstats.py`` gained ``cfar_pd_steady`` then,
  and no value the recorded reports had before moved.  Its own
  count of that closed form, ``SceneCfar.monte_carlo``, is not in a report:
  ``tools/upstream_report.py`` runs it at the pin and keeps the counts beside
  the reports.  0.2.41:
  its statistical engine moves every target during the frame -- a target's
  ``range_m`` is where it is at the first chirp, its peak reads at
  ``range_map_m``, each row gains ``range_walk_loss_db`` / ``snr_cell_moving_db`` /
  ``pd_moving``, and the masking table reads the interferer's own moving
  response; its example 00 prints 42.81 / +0.12 dB for row A's config, was
  42.82 / +0.10; the modules below are the same text as before.  0.2.40,
  fmcw_radar#55: its report tool takes a table of targets from outside,
  ``--targets``, and a target beyond the unambiguous velocity now carries the
  velocity the map reads, the number of folds and the range walk over the
  frame; row A's recorded reports gain those ten keys and no other value moves;
  the modules below are the same text as before.  0.2.39: its
  example 00 also prints the two engines' difference on row A's config,
  fmcw_radar#53; 0.2.38: its noise figure can be read off the receiver's NF-vs-gain figure at the
  config's gain, ``frontend.nf_from: figure``, and it carries the three 10 dBi
  sub-array configs at 36 dB of gain this library asked for in
  fmcw_radar#50.  Since 0.2.37 its default antennas are one element's
  3.5 dBi; the table's single-antenna rows stay at 10 dBi, so row A reads a
  sub-array config.  But for ``cfarstats.py`` the seven modules below are the
  same text as at 0.2.36):

  - ``processing/detection.py``, ``processing/cfar.py``,
    ``processing/windows.py`` (verbatim),
  - ``processing/rd.py`` (verbatim since fmcw_radar#44: nothing of its config
    layer is imported when it loads; this library calls ``doppler_fft``,
    ``power_db``, ``read_peak`` and ``noise_floor``, none of which takes a
    config),
  - ``processing/cfarstats.py`` (verbatim, new with fmcw_radar#44: what a
    map's windows and zero-padding do to a CA-CFAR -- the SNR a steady target
    needs for a given Pd on that map.  Imports ``detection``, ``cfar`` and
    ``windows`` beside it, numpy and scipy),
  - ``link/compliance.py`` (verbatim since fmcw_radar#42: nothing of
    fmcw_radar is imported when it loads; this library calls its
    ``check_emission`` with ``jcas60.sources.fcc_number`` as the function
    that looks a limit up, and never its ``check(cfg)``; since 0.2.35 it also
    takes a measured occupied band, reported beside the verdict -- this library
    hands it none),
  - ``link/compression.py`` (verbatim; numpy only: the Rapp limiter the
    simulation puts in the receiver and the small-signal theory the closed
    form uses for the same thing),
  - ``examples/expected/00_single_target_rd_map.txt`` (its example 00 as
    printed: the two engines' difference is read from it.  Since 0.2.39
    (fmcw_radar#53) it prints that difference on row A's config too, after
    its default config's -- since 0.2.37 the 3.5 dBi element at 40 dB on its
    own ADPLL; row A's line is found by its config's name, not its place).

  fmcw_radar's budget report of its ``radar_60g_subarray_g36_x10lo.yaml``
  (row A: its 10 dBi sub-array radar at 36 dB of gain on the LO file every row
  reads) is not a file of its repository; it is regenerated from the pinned
  commit by ``tools/upstream_report.py`` and kept in ``jcas60/data/upstream/``,
  and so are the reports of two other configs of the same commit: ``adpll``
  (``radar_60g_subarray_g36.yaml``, the same radar on its own ADPLL: the row
  put beside) and ``leakage`` (``radar_60g_subarray_g36_x10lo_leakage.yaml``,
  row A with its leakage model and IF high-pass on, on the same x10 LO:
  row A's leakage in the table's section 5).  The scenes' target tables
  (``scene_<name>.yaml``, written by ``jcas60.row_a_scene``), the reports on
  them and fmcw_radar's own counts (``fmcw_radar_counted_scene_<name>.json``)
  are kept there the same way.

Local changes
-------------
None: every file is verbatim (``tools/vendor_check.py --strict``: 21 files,
21 verbatim).  A change to a vendored body goes upstream first (an issue there), then is
re-vendored at a new pin.
"""
