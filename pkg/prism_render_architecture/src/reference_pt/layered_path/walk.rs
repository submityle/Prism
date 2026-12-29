use super::prefix::{attenuation, PrefixTransfer};
use super::*;

impl LayeredPath {
    pub(super) fn sample_walk<S: SampleSource>(
        &self,
        wo: Vec3,
        normal: Vec3,
        rng: &mut BudgetedSource<'_, S>,
    ) -> Result<Option<LayeredPathSample>, LayeredPathError> {
        if normal.dot(wo) <= 0.0 {
            let Some(sample) = self.substrate.bsdf.sample(wo, normal, rng) else {
                return Ok(None);
            };
            return Ok(Some(LayeredPathSample {
                direction: sample.direction,
                weight: checked(
                    sample
                        .value
                        .scale(normal.dot(sample.direction).abs() / sample.pdf),
                )?,
                delta: sample.specular,
                events: 1,
            }));
        }
        let mut boundary = 0usize;
        let mut direction = wo.negate();
        let mut weight = Vec3::ONE;
        let mut delta = true;
        for event in 0..self.budget.max_events {
            let Some(sample) = self.lobe(boundary).sample(direction.negate(), normal, rng) else {
                rng.check()?;
                return Ok(None);
            };
            rng.check()?;
            if sample.pdf <= 0.0 || !sample.pdf.is_finite() || !sample.direction.is_finite() {
                return Err(LayeredPathError::InvalidResult);
            }
            weight = checked(
                weight
                    .mul(sample.value)
                    .scale(normal.dot(sample.direction).abs() / sample.pdf),
            )?;
            direction = sample.direction;
            delta &= sample.specular;
            if weight.max_component() == 0.0 {
                return Ok(None);
            }
            if normal.dot(direction) > 0.0 && boundary == 0 {
                return Ok(Some(LayeredPathSample {
                    direction,
                    weight,
                    delta,
                    events: event + 1,
                }));
            }
            if event + 1 >= self.budget.roulette_start && !roulette(&mut weight, rng)? {
                return Ok(None);
            }
            self.advance(&mut boundary, direction, normal, &mut weight)?;
            if weight.max_component() == 0.0 {
                return Ok(None);
            }
        }
        Err(LayeredPathError::EventBudgetExceeded)
    }

    pub(super) fn evaluate_walk<S: SampleSource>(
        &self,
        wo: Vec3,
        normal: Vec3,
        connector: usize,
        target: PrefixTransfer,
        rng: &mut BudgetedSource<'_, S>,
    ) -> Result<Vec3, LayeredPathError> {
        let mut boundary = 0usize;
        let mut direction = wo.negate();
        let mut weight = Vec3::ONE;
        let mut result = Vec3::ZERO;
        for event in 0..self.budget.max_events {
            let lobe = self.lobe(boundary);
            if boundary == connector {
                let value = checked(lobe.evaluate(direction.negate(), target.direction, normal))?;
                result = checked(result.add(weight.mul(value).mul(target.transmittance)))?;
            }
            let Some(sample) = lobe.sample(direction.negate(), normal, rng) else {
                rng.check()?;
                return Ok(result);
            };
            rng.check()?;
            if sample.pdf <= 0.0 || !sample.pdf.is_finite() || !sample.direction.is_finite() {
                return Err(LayeredPathError::InvalidResult);
            }
            weight = checked(
                weight
                    .mul(sample.value)
                    .scale(normal.dot(sample.direction).abs() / sample.pdf),
            )?;
            direction = sample.direction;
            if weight.max_component() == 0.0 || (boundary == 0 && normal.dot(direction) > 0.0) {
                return Ok(result);
            }
            if event + 1 >= self.budget.roulette_start && !roulette(&mut weight, rng)? {
                return Ok(result);
            }
            self.advance(&mut boundary, direction, normal, &mut weight)?;
            if weight.max_component() == 0.0 {
                return Ok(result);
            }
        }
        Err(LayeredPathError::EventBudgetExceeded)
    }

    fn advance(
        &self,
        boundary: &mut usize,
        direction: Vec3,
        normal: Vec3,
        weight: &mut Vec3,
    ) -> Result<(), LayeredPathError> {
        let cosine = normal.dot(direction);
        if !cosine.is_finite() || cosine == 0.0 {
            return Err(LayeredPathError::InvalidResult);
        }
        let segment = if cosine > 0.0 {
            boundary
                .checked_sub(1)
                .ok_or(LayeredPathError::InvalidResult)?
        } else {
            *boundary
        };
        let medium = self
            .layers
            .get(segment)
            .ok_or(LayeredPathError::UnsupportedSubstrate)?;
        *weight = checked(weight.mul(attenuation(
            medium.absorption,
            f64::from(medium.thickness) / f64::from(cosine.abs()),
        )))?;
        if cosine > 0.0 {
            *boundary -= 1;
        } else {
            *boundary += 1;
        }
        Ok(())
    }
}

fn roulette<S: SampleSource>(
    weight: &mut Vec3,
    rng: &mut BudgetedSource<'_, S>,
) -> Result<bool, LayeredPathError> {
    let p = weight.max_component().min(0.95);
    if p <= 0.0 {
        return Ok(false);
    }
    let sample = rng.next_f32();
    rng.check()?;
    if sample >= p {
        Ok(false)
    } else {
        *weight = checked(weight.scale(1.0 / p))?;
        Ok(true)
    }
}
