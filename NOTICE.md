# Sources and reuse

The MIT license in this repository covers original code, documentation and generated fixtures. There are no customer captures, device identifiers, third-party training data, firmware binaries or upstream subject recordings in this release.

- [Consumer NLOS](https://github.com/sidsoma/consumer-nlos/tree/15314de422a765a2d1b72ea7037dfafb2f908d7c) by sidsoma is a separately downloaded MIT-licensed research implementation. The host protocol is implemented independently from its published driver and STM32 source. The optional comparison imports pinned upstream functions locally. Review upstream and vendor notices before using or distributing firmware. Access data at its source. No rights to upstream captures are granted here.
- The acquisition assumptions follow the [VL53L8CH documentation](https://www.st.com/en/imaging-and-photonics-solutions/vl53l8ch.html) and [P-NUCLEO-53L8A1 kit page](https://www.st.com/en/evaluation-tools/p-nucleo-53l8a1.html). No vendor endorsement is implied.
- The temporal CNN experiment adapts the architecture of [DENALI](https://github.com/NikhilBehari/denali/tree/098416a8a237afe07496bfbd41bb3f6c7ef4039c), with its [MIT notice](experiments/DENALI-LICENSE.txt). Its code targets a different sensor. No original checkpoint or form-restricted training data is included.
- The web UI embeds regular, semibold and bold [Public Sans](https://github.com/uswds/public-sans/tree/e40fcf567e44b4f5f08a658247663275fa1ad741) files. See the [license](src/hiddenlight/web/PublicSans-LICENSE.md) and [SIL Open Font License](src/hiddenlight/web/OFL.txt).

The sample names describe controlled synthetic scenes. The independent truth channel in the collection guide is an operator-supplied record, never a field inferred from tracking output.
