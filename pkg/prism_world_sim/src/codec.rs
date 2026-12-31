use alloc::vec::Vec;
use core::convert::TryFrom;

use crate::cryosphere::{IceDelta, SnowDelta};
use crate::disturbance::{DisturbanceDelta, DisturbanceKind, DISTURBANCE_ENTRY_BYTES};
use crate::ecology::EcologyDelta;
use crate::hydrology::FlowDelta;
use crate::lake::{LakeDelta, LAKE_ENTRY_BYTES};
use crate::population::{PopulationDelta, Species, POPULATION_CEILING, POPULATION_ENTRY_BYTES};
use crate::sim::SimulationDelta;
use crate::types::CellCoord;
use crate::voxel::{FragmentDelta, VoxelDelta};

const MAGIC: [u8; 4] = *b"PWSM";
const VERSION: u16 = 6;

/// Stable binary codec failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CodecError {
    /// Input ended before a complete value was available.
    Truncated,
    /// The four-byte stream marker was not recognized.
    InvalidMagic,
    /// The stream version is not supported.
    UnsupportedVersion,
    /// A record count cannot fit in the remaining input.
    CountOverflow,
    /// A record contains an invalid value.
    InvalidRecord,
    /// Bytes remain after the final declared record.
    TrailingBytes,
    /// The input exceeds the decoder's resource budget.
    SizeLimit,
}

/// Resource limits applied before allocating decoded record vectors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaDecodeLimits {
    /// Maximum encoded input size in bytes.
    pub max_bytes: usize,
    /// Maximum total number of decoded records.
    pub max_records: usize,
}

impl Default for DeltaDecodeLimits {
    fn default() -> Self {
        Self {
            max_bytes: 16 * 1024 * 1024,
            max_records: 1_000_000,
        }
    }
}

/// Encodes a simulation delta using stable little-endian integer records.
pub fn encode_delta(delta: &SimulationDelta) -> Result<Vec<u8>, CodecError> {
    let counts = [
        delta.voxel_deltas.len(),
        delta.fragment_deltas.len(),
        delta.flow_deltas.len(),
        delta.ecology_deltas.len(),
        delta.snow_deltas.len(),
        delta.ice_deltas.len(),
        delta.population_deltas.len(),
        delta.disturbance_deltas.len(),
        delta.lake_deltas.len(),
    ];
    for count in counts {
        u32::try_from(count).map_err(|_| CodecError::CountOverflow)?;
    }
    for item in &delta.voxel_deltas {
        if item.before_mass < item.after_mass
            || item.before_mass - item.after_mass != item.removed_mass
        {
            return Err(CodecError::InvalidRecord);
        }
    }
    for item in &delta.fragment_deltas {
        if item.mass == 0 {
            return Err(CodecError::InvalidRecord);
        }
    }
    for item in &delta.flow_deltas {
        if item.amount == 0 || item.from == item.to {
            return Err(CodecError::InvalidRecord);
        }
    }
    for item in &delta.ice_deltas {
        if item.before_water.saturating_add(item.before_ice)
            != item.after_water.saturating_add(item.after_ice)
        {
            return Err(CodecError::InvalidRecord);
        }
    }
    for item in &delta.population_deltas {
        if !item.is_closed() || item.after > POPULATION_CEILING {
            return Err(CodecError::InvalidRecord);
        }
    }
    // A disturbance never adds biomass, so the direction of the transition is
    // part of the record's validity and is enforced on both sides of the stream.
    for item in &delta.disturbance_deltas {
        if item.before_biomass < item.after_biomass {
            return Err(CodecError::InvalidRecord);
        }
    }
    // The lake ledger only emits a record for a cell whose water really moved,
    // and it emits the records in the canonical ascending coordinate order its
    // replay validates, so both properties are part of the stream.
    let mut previous_lake: Option<CellCoord> = None;
    for item in &delta.lake_deltas {
        if item.before_water == item.after_water {
            return Err(CodecError::InvalidRecord);
        }
        if let Some(previous) = previous_lake
            && previous >= item.coord
        {
            return Err(CodecError::InvalidRecord);
        }
        previous_lake = Some(item.coord);
    }
    let mut output = Vec::new();
    output.extend_from_slice(&MAGIC);
    put_u16(&mut output, VERSION);
    put_u64(&mut output, delta.tick);
    put_u32(&mut output, delta.voxel_deltas.len() as u32);
    put_u32(&mut output, delta.fragment_deltas.len() as u32);
    put_u32(&mut output, delta.flow_deltas.len() as u32);
    put_u32(&mut output, delta.ecology_deltas.len() as u32);
    put_u32(&mut output, delta.snow_deltas.len() as u32);
    put_u32(&mut output, delta.ice_deltas.len() as u32);
    put_u32(&mut output, delta.population_deltas.len() as u32);
    put_u32(&mut output, delta.disturbance_deltas.len() as u32);
    put_u32(&mut output, delta.lake_deltas.len() as u32);
    for item in &delta.voxel_deltas {
        put_coord(&mut output, item.coord);
        put_u16(&mut output, item.material);
        put_u16(&mut output, item.hardness);
        put_u32(&mut output, item.before_mass);
        put_u32(&mut output, item.after_mass);
        put_u32(&mut output, item.removed_mass);
    }
    for item in &delta.fragment_deltas {
        put_u64(&mut output, item.stable_key);
        put_coord(&mut output, item.origin);
        put_u32(&mut output, item.mass);
        put_u16(&mut output, item.material);
        for velocity in item.velocity {
            put_i16(&mut output, velocity);
        }
    }
    for item in &delta.flow_deltas {
        put_coord(&mut output, item.from);
        put_coord(&mut output, item.to);
        put_u32(&mut output, item.amount);
    }
    for item in &delta.ecology_deltas {
        put_coord(&mut output, item.coord);
        put_u32(&mut output, item.before_biomass);
        put_u32(&mut output, item.after_biomass);
        put_u16(&mut output, item.moisture);
        put_u16(&mut output, item.stress);
    }
    for item in &delta.snow_deltas {
        put_coord(&mut output, item.coord);
        put_u32(&mut output, item.before_depth_mm);
        put_u32(&mut output, item.after_depth_mm);
        put_u32(&mut output, item.accumulated_mm);
        put_u32(&mut output, item.melted_mm);
        put_u32(&mut output, item.melt_water);
    }
    for item in &delta.ice_deltas {
        put_coord(&mut output, item.coord);
        put_u32(&mut output, item.before_water);
        put_u32(&mut output, item.after_water);
        put_u32(&mut output, item.before_ice);
        put_u32(&mut output, item.after_ice);
        put_u32(&mut output, item.frozen);
        put_u32(&mut output, item.thawed);
    }
    for item in &delta.population_deltas {
        put_coord(&mut output, item.coord);
        put_u16(&mut output, item.species.index() as u16);
        put_u32(&mut output, item.before);
        put_u32(&mut output, item.after);
        put_u32(&mut output, item.born);
        put_u32(&mut output, item.died);
        put_u32(&mut output, item.eaten);
        put_u32(&mut output, item.intake);
        put_u32(&mut output, item.emigrated);
        put_u32(&mut output, item.immigrated);
    }
    for item in &delta.disturbance_deltas {
        put_coord(&mut output, item.coord);
        put_u16(&mut output, item.kind.index() as u16);
        put_u32(&mut output, item.before_biomass);
        put_u32(&mut output, item.after_biomass);
        put_u16(&mut output, item.before_fertility);
        put_u16(&mut output, item.after_fertility);
    }
    for item in &delta.lake_deltas {
        put_coord(&mut output, item.coord);
        put_u32(&mut output, item.before_water);
        put_u32(&mut output, item.after_water);
    }
    Ok(output)
}

/// Decodes a stable little-endian simulation delta.
pub fn decode_delta(input: &[u8]) -> Result<SimulationDelta, CodecError> {
    decode_delta_with_limits(input, DeltaDecodeLimits::default())
}

/// Decodes a simulation delta under explicit input and allocation limits.
pub fn decode_delta_with_limits(
    input: &[u8],
    limits: DeltaDecodeLimits,
) -> Result<SimulationDelta, CodecError> {
    if input.len() > limits.max_bytes {
        return Err(CodecError::SizeLimit);
    }
    let mut reader = Reader { input, offset: 0 };
    if reader.take(4)? != MAGIC {
        return Err(CodecError::InvalidMagic);
    }
    if reader.u16()? != VERSION {
        return Err(CodecError::UnsupportedVersion);
    }
    let tick = reader.u64()?;
    let voxel_count = reader.count(28)?;
    let fragment_count = reader.count(32)?;
    let flow_count = reader.count(28)?;
    let ecology_count = reader.count(24)?;
    let snow_count = reader.count(32)?;
    let ice_count = reader.count(36)?;
    let population_count = reader.count(POPULATION_ENTRY_BYTES as usize)?;
    let disturbance_count = reader.count(DISTURBANCE_ENTRY_BYTES as usize)?;
    let lake_count = reader.count(LAKE_ENTRY_BYTES)?;
    let total = voxel_count
        .checked_add(fragment_count)
        .and_then(|count| count.checked_add(flow_count))
        .and_then(|count| count.checked_add(ecology_count))
        .and_then(|count| count.checked_add(snow_count))
        .and_then(|count| count.checked_add(ice_count))
        .and_then(|count| count.checked_add(population_count))
        .and_then(|count| count.checked_add(disturbance_count))
        .and_then(|count| count.checked_add(lake_count))
        .ok_or(CodecError::CountOverflow)?;
    if total > limits.max_records {
        return Err(CodecError::SizeLimit);
    }
    let mut delta = SimulationDelta {
        tick,
        voxel_deltas: Vec::with_capacity(voxel_count),
        fragment_deltas: Vec::with_capacity(fragment_count),
        flow_deltas: Vec::with_capacity(flow_count),
        ecology_deltas: Vec::with_capacity(ecology_count),
        snow_deltas: Vec::with_capacity(snow_count),
        ice_deltas: Vec::with_capacity(ice_count),
        population_deltas: Vec::with_capacity(population_count),
        disturbance_deltas: Vec::with_capacity(disturbance_count),
        lake_deltas: Vec::with_capacity(lake_count),
    };
    for _ in 0..voxel_count {
        let coord = reader.coord()?;
        let material = reader.u16()?;
        let hardness = reader.u16()?;
        let before_mass = reader.u32()?;
        let after_mass = reader.u32()?;
        let removed_mass = reader.u32()?;
        if before_mass < after_mass || before_mass - after_mass != removed_mass {
            return Err(CodecError::InvalidRecord);
        }
        delta.voxel_deltas.push(VoxelDelta {
            coord,
            material,
            hardness,
            before_mass,
            after_mass,
            removed_mass,
        });
    }
    for _ in 0..fragment_count {
        let stable_key = reader.u64()?;
        let origin = reader.coord()?;
        let mass = reader.u32()?;
        let material = reader.u16()?;
        let velocity = [reader.i16()?, reader.i16()?, reader.i16()?];
        if mass == 0 {
            return Err(CodecError::InvalidRecord);
        }
        delta.fragment_deltas.push(FragmentDelta {
            stable_key,
            origin,
            mass,
            material,
            velocity,
        });
    }
    for _ in 0..flow_count {
        let from = reader.coord()?;
        let to = reader.coord()?;
        let amount = reader.u32()?;
        if amount == 0 || from == to {
            return Err(CodecError::InvalidRecord);
        }
        delta.flow_deltas.push(FlowDelta { from, to, amount });
    }
    for _ in 0..ecology_count {
        let coord = reader.coord()?;
        let before_biomass = reader.u32()?;
        let after_biomass = reader.u32()?;
        let moisture = reader.u16()?;
        let stress = reader.u16()?;
        delta.ecology_deltas.push(EcologyDelta {
            coord,
            before_biomass,
            after_biomass,
            moisture,
            stress,
        });
    }
    for _ in 0..snow_count {
        let coord = reader.coord()?;
        let before_depth_mm = reader.u32()?;
        let after_depth_mm = reader.u32()?;
        let accumulated_mm = reader.u32()?;
        let melted_mm = reader.u32()?;
        let melt_water = reader.u32()?;
        delta.snow_deltas.push(SnowDelta {
            coord,
            before_depth_mm,
            after_depth_mm,
            accumulated_mm,
            melted_mm,
            melt_water,
        });
    }
    for _ in 0..ice_count {
        let coord = reader.coord()?;
        let before_water = reader.u32()?;
        let after_water = reader.u32()?;
        let before_ice = reader.u32()?;
        let after_ice = reader.u32()?;
        let frozen = reader.u32()?;
        let thawed = reader.u32()?;
        if before_water.saturating_add(before_ice) != after_water.saturating_add(after_ice) {
            return Err(CodecError::InvalidRecord);
        }
        delta.ice_deltas.push(IceDelta {
            coord,
            before_water,
            after_water,
            before_ice,
            after_ice,
            frozen,
            thawed,
        });
    }
    for _ in 0..population_count {
        let coord = reader.coord()?;
        let species = Species::from_index(reader.u16()?).ok_or(CodecError::InvalidRecord)?;
        let before = reader.u32()?;
        let after = reader.u32()?;
        let born = reader.u32()?;
        let died = reader.u32()?;
        let eaten = reader.u32()?;
        let intake = reader.u32()?;
        let emigrated = reader.u32()?;
        let immigrated = reader.u32()?;
        let entry = PopulationDelta {
            coord,
            species,
            before,
            after,
            born,
            died,
            eaten,
            intake,
            emigrated,
            immigrated,
        };
        // The accounting identity and the stock ceiling are the two invariants a
        // replay relies on, so a stream that violates either one is not a
        // population delta at all.
        if !entry.is_closed() || after > POPULATION_CEILING {
            return Err(CodecError::InvalidRecord);
        }
        delta.population_deltas.push(entry);
    }
    for _ in 0..disturbance_count {
        let coord = reader.coord()?;
        let kind = DisturbanceKind::from_index(reader.u16()?).ok_or(CodecError::InvalidRecord)?;
        let before_biomass = reader.u32()?;
        let after_biomass = reader.u32()?;
        let before_fertility = reader.u16()?;
        let after_fertility = reader.u16()?;
        // The record must be a clearing, never a growth, so a stream that claims
        // the opposite direction is rejected before it reaches the delta.
        if before_biomass < after_biomass {
            return Err(CodecError::InvalidRecord);
        }
        delta.disturbance_deltas.push(DisturbanceDelta {
            coord,
            kind,
            before_biomass,
            after_biomass,
            before_fertility,
            after_fertility,
        });
    }
    for _ in 0..lake_count {
        let coord = reader.coord()?;
        let before_water = reader.u32()?;
        let after_water = reader.u32()?;
        // A record that names no transition, or that breaks the canonical order,
        // is not a ledger record and is refused before it reaches the delta.
        if before_water == after_water {
            return Err(CodecError::InvalidRecord);
        }
        if let Some(previous) = delta.lake_deltas.last()
            && previous.coord >= coord
        {
            return Err(CodecError::InvalidRecord);
        }
        delta.lake_deltas.push(LakeDelta {
            coord,
            before_water,
            after_water,
        });
    }
    if reader.offset != input.len() {
        return Err(CodecError::TrailingBytes);
    }
    Ok(delta)
}

struct Reader<'a> {
    input: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], CodecError> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or(CodecError::Truncated)?;
        let value = self
            .input
            .get(self.offset..end)
            .ok_or(CodecError::Truncated)?;
        self.offset = end;
        Ok(value)
    }

    fn count(&mut self, record_size: usize) -> Result<usize, CodecError> {
        let count = self.u32()? as usize;
        let bytes = count
            .checked_mul(record_size)
            .ok_or(CodecError::CountOverflow)?;
        if bytes > self.input.len().saturating_sub(self.offset) {
            return Err(CodecError::CountOverflow);
        }
        Ok(count)
    }

    fn u16(&mut self) -> Result<u16, CodecError> {
        Ok(u16::from_le_bytes(
            self.take(2)?
                .try_into()
                .map_err(|_| CodecError::Truncated)?,
        ))
    }

    fn i16(&mut self) -> Result<i16, CodecError> {
        Ok(i16::from_le_bytes(
            self.take(2)?
                .try_into()
                .map_err(|_| CodecError::Truncated)?,
        ))
    }

    fn u32(&mut self) -> Result<u32, CodecError> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| CodecError::Truncated)?,
        ))
    }

    fn u64(&mut self) -> Result<u64, CodecError> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| CodecError::Truncated)?,
        ))
    }

    fn coord(&mut self) -> Result<CellCoord, CodecError> {
        Ok(CellCoord::new(
            i32::from_le_bytes(
                self.take(4)?
                    .try_into()
                    .map_err(|_| CodecError::Truncated)?,
            ),
            i32::from_le_bytes(
                self.take(4)?
                    .try_into()
                    .map_err(|_| CodecError::Truncated)?,
            ),
            i32::from_le_bytes(
                self.take(4)?
                    .try_into()
                    .map_err(|_| CodecError::Truncated)?,
            ),
        ))
    }
}

fn put_u16(output: &mut Vec<u8>, value: u16) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn put_i16(output: &mut Vec<u8>, value: i16) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn put_coord(output: &mut Vec<u8>, value: CellCoord) {
    output.extend_from_slice(&value.x.to_le_bytes());
    output.extend_from_slice(&value.y.to_le_bytes());
    output.extend_from_slice(&value.z.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cryosphere::{IceDelta, SnowDelta};
    use crate::lake::LakeDelta;
    use crate::sim::SimulationDelta;
    use alloc::vec;

    #[test]
    fn codec_round_trip_is_stable() {
        let delta = SimulationDelta {
            tick: 7,
            voxel_deltas: vec![VoxelDelta {
                coord: CellCoord::new(-2, 1, 4),
                material: 3,
                hardness: 2,
                before_mass: 9,
                after_mass: 6,
                removed_mass: 3,
            }],
            fragment_deltas: vec![FragmentDelta {
                stable_key: 11,
                origin: CellCoord::new(-2, 1, 4),
                mass: 3,
                material: 3,
                velocity: [0, -1, 2],
            }],
            flow_deltas: vec![FlowDelta {
                from: CellCoord::new(0, 0, 0),
                to: CellCoord::new(1, 0, 0),
                amount: 4,
            }],
            ecology_deltas: vec![EcologyDelta {
                coord: CellCoord::new(2, 0, 0),
                before_biomass: 4,
                after_biomass: 5,
                moisture: 100,
                stress: 20,
            }],
            snow_deltas: vec![SnowDelta {
                coord: CellCoord::new(0, 0, 0),
                before_depth_mm: 10,
                after_depth_mm: 20,
                accumulated_mm: 15,
                melted_mm: 5,
                melt_water: 1,
            }],
            ice_deltas: vec![IceDelta {
                coord: CellCoord::new(0, 0, 0),
                before_water: 8,
                after_water: 6,
                before_ice: 2,
                after_ice: 4,
                frozen: 2,
                thawed: 0,
            }],
            population_deltas: vec![PopulationDelta {
                coord: CellCoord::new(2, 0, 0),
                species: Species::Hunter,
                before: 20,
                after: 18,
                born: 1,
                died: 2,
                eaten: 1,
                intake: 0,
                emigrated: 0,
                immigrated: 0,
            }],
            disturbance_deltas: vec![DisturbanceDelta {
                coord: CellCoord::new(0, 0, 0),
                kind: DisturbanceKind::Windthrow,
                before_biomass: 9,
                after_biomass: 0,
                before_fertility: 60_000,
                after_fertility: 60_512,
            }],
            lake_deltas: vec![LakeDelta {
                coord: CellCoord::new(3, 0, 1),
                before_water: 40,
                after_water: 45,
            }],
        };
        let encoded = encode_delta(&delta).unwrap();
        assert_eq!(decode_delta(&encoded), Ok(delta.clone()));
        assert_eq!(encode_delta(&decode_delta(&encoded).unwrap()), Ok(encoded));
    }

    #[test]
    fn encoder_rejects_non_canonical_records() {
        let invalid = SimulationDelta {
            voxel_deltas: vec![VoxelDelta {
                coord: CellCoord::new(0, 0, 0),
                material: 1,
                hardness: 0,
                before_mass: 1,
                after_mass: 1,
                removed_mass: 1,
            }],
            ..SimulationDelta::default()
        };
        assert_eq!(encode_delta(&invalid), Err(CodecError::InvalidRecord));
    }

    #[test]
    fn encoder_rejects_an_open_population_record() {
        // `before + born = 5` but `after + died = 6`, so the record cannot be
        // the result of any conserved transition and must not reach the wire.
        let invalid = SimulationDelta {
            population_deltas: vec![PopulationDelta {
                coord: CellCoord::new(0, 0, 0),
                species: Species::Grazer,
                before: 4,
                after: 4,
                born: 1,
                died: 2,
                eaten: 0,
                intake: 0,
                emigrated: 0,
                immigrated: 0,
            }],
            ..SimulationDelta::default()
        };
        assert_eq!(encode_delta(&invalid), Err(CodecError::InvalidRecord));
    }

    #[test]
    fn decoder_enforces_explicit_record_budget() {
        let delta = SimulationDelta {
            flow_deltas: vec![FlowDelta {
                from: CellCoord::new(0, 0, 0),
                to: CellCoord::new(1, 0, 0),
                amount: 1,
            }],
            ..SimulationDelta::default()
        };
        let encoded = encode_delta(&delta).unwrap();
        assert_eq!(
            decode_delta_with_limits(
                &encoded,
                DeltaDecodeLimits {
                    max_bytes: encoded.len(),
                    max_records: 0,
                }
            ),
            Err(CodecError::SizeLimit)
        );
    }
}
