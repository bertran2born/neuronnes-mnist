use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;

const IMAGE_SIDE: usize = 28;
const INPUT_SIZE: usize = IMAGE_SIDE * IMAGE_SIDE;
const HIDDEN_SIZE: usize = 20;
const OUTPUT_SIZE: usize = 10;
const TRAIN_COUNT: usize = 55_000;
const VALIDATION_COUNT: usize = 5_000;
const TEST_COUNT: usize = 10_000;
const SEED: u64 = 42;
const MODEL_PATH: &str = "784.20.10.softmax-v1.bin";
const MODEL_MAGIC: &[u8; 8] = b"MNISTMLP";
const MODEL_VERSION: u32 = 1;

#[derive(Clone, Copy)]
struct TrainingConfig {
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    seed: u64,
}

const DEFAULT_CONFIG: TrainingConfig = TrainingConfig {
    epochs: 10,
    batch_size: 64,
    learning_rate: 0.1,
    seed: SEED,
};

#[derive(Debug)]
struct Dataset {
    images: Vec<u8>,
    labels: Vec<u8>,
}

impl Dataset {
    fn load(image_path: impl AsRef<Path>, label_path: impl AsRef<Path>) -> io::Result<Self> {
        let image_bytes = fs::read(image_path)?;
        let label_bytes = fs::read(label_path)?;
        Self::from_idx_bytes(&image_bytes, &label_bytes)
    }

    fn from_idx_bytes(image_bytes: &[u8], label_bytes: &[u8]) -> io::Result<Self> {
        fn header_u32(bytes: &[u8], offset: usize, kind: &str) -> io::Result<u32> {
            let field = bytes.get(offset..offset + 4).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("truncated IDX {kind} header"),
                )
            })?;
            Ok(u32::from_be_bytes(field.try_into().expect("four bytes")))
        }

        let image_magic = header_u32(image_bytes, 0, "image")?;
        let image_count = header_u32(image_bytes, 4, "image")? as usize;
        let rows = header_u32(image_bytes, 8, "image")? as usize;
        let columns = header_u32(image_bytes, 12, "image")? as usize;
        let label_magic = header_u32(label_bytes, 0, "label")?;
        let label_count = header_u32(label_bytes, 4, "label")? as usize;

        if image_magic != 2051 {
            return invalid_data(format!("invalid image magic {image_magic}, expected 2051"));
        }
        if label_magic != 2049 {
            return invalid_data(format!("invalid label magic {label_magic}, expected 2049"));
        }
        if image_count != label_count {
            return invalid_data(format!(
                "image count {image_count} differs from label count {label_count}"
            ));
        }
        if (rows, columns) != (IMAGE_SIDE, IMAGE_SIDE) {
            return invalid_data(format!(
                "invalid image dimensions {rows}x{columns}, expected 28x28"
            ));
        }

        let pixel_count = image_count
            .checked_mul(INPUT_SIZE)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "IDX length overflow"))?;
        let expected_images = 16_usize
            .checked_add(pixel_count)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "IDX length overflow"))?;
        let expected_labels = 8_usize
            .checked_add(label_count)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "IDX length overflow"))?;
        if image_bytes.len() != expected_images {
            return invalid_data(format!(
                "invalid image file length {}, expected {expected_images}",
                image_bytes.len()
            ));
        }
        if label_bytes.len() != expected_labels {
            return invalid_data(format!(
                "invalid label file length {}, expected {expected_labels}",
                label_bytes.len()
            ));
        }

        let labels = label_bytes[8..].to_vec();
        if let Some((index, label)) = labels.iter().enumerate().find(|(_, label)| **label > 9) {
            return invalid_data(format!("label {label} at index {index} is outside 0..=9"));
        }
        Ok(Self {
            images: image_bytes[16..].to_vec(),
            labels,
        })
    }

    fn len(&self) -> usize {
        self.labels.len()
    }

    fn image(&self, index: usize) -> io::Result<&[u8]> {
        if index >= self.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "image index {index} outside dataset of length {}",
                    self.len()
                ),
            ));
        }
        let start = index * INPUT_SIZE;
        Ok(&self.images[start..start + INPUT_SIZE])
    }

    fn label(&self, index: usize) -> io::Result<usize> {
        self.labels
            .get(index)
            .map(|label| *label as usize)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "label index {index} outside dataset of length {}",
                        self.len()
                    ),
                )
            })
    }
}

fn invalid_data<T>(message: impl Into<String>) -> io::Result<T> {
    Err(io::Error::new(io::ErrorKind::InvalidData, message.into()))
}

#[derive(Clone)]
struct Network {
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
    weights_0: Vec<f64>,
    biases_0: Vec<f64>,
    weights_1: Vec<f64>,
    biases_1: Vec<f64>,
}

impl Network {
    fn xavier(input_size: usize, hidden_size: usize, output_size: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let limit_0 = (6.0 / (input_size + hidden_size) as f64).sqrt();
        let limit_1 = (6.0 / (hidden_size + output_size) as f64).sqrt();
        Self {
            input_size,
            hidden_size,
            output_size,
            weights_0: (0..input_size * hidden_size)
                .map(|_| rng.random_range(-limit_0..=limit_0))
                .collect(),
            biases_0: vec![0.0; hidden_size],
            weights_1: (0..hidden_size * output_size)
                .map(|_| rng.random_range(-limit_1..=limit_1))
                .collect(),
            biases_1: vec![0.0; output_size],
        }
    }

    fn forward(&self, input: &[f64], cache: &mut ForwardCache) {
        assert_eq!(input.len(), self.input_size);
        assert_eq!(cache.hidden_preactivations.len(), self.hidden_size);
        assert_eq!(cache.probabilities.len(), self.output_size);

        for hidden in 0..self.hidden_size {
            let row = &self.weights_0[hidden * self.input_size..(hidden + 1) * self.input_size];
            let z = self.biases_0[hidden]
                + row
                    .iter()
                    .zip(input)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>();
            cache.hidden_preactivations[hidden] = z;
            cache.hidden_activations[hidden] = sigmoid(z);
        }

        for output in 0..self.output_size {
            let row = &self.weights_1[output * self.hidden_size..(output + 1) * self.hidden_size];
            cache.output_logits[output] = self.biases_1[output]
                + row
                    .iter()
                    .zip(&cache.hidden_activations)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>();
        }
        stable_softmax(&cache.output_logits, &mut cache.probabilities);
    }

    fn backward(
        &self,
        input: &[f64],
        target: usize,
        cache: &ForwardCache,
        gradients: &mut Gradients,
    ) {
        let mut output_delta = cache.probabilities.clone();
        output_delta[target] -= 1.0;

        for (output, &delta) in output_delta.iter().enumerate() {
            gradients.biases_1[output] += delta;
            for hidden in 0..self.hidden_size {
                gradients.weights_1[output * self.hidden_size + hidden] +=
                    delta * cache.hidden_activations[hidden];
            }
        }

        for hidden in 0..self.hidden_size {
            let propagated = (0..self.output_size)
                .map(|output| {
                    self.weights_1[output * self.hidden_size + hidden] * output_delta[output]
                })
                .sum::<f64>();
            let activation = cache.hidden_activations[hidden];
            let delta = propagated * activation * (1.0 - activation);
            gradients.biases_0[hidden] += delta;
            for (input_index, &input_value) in input.iter().enumerate() {
                gradients.weights_0[hidden * self.input_size + input_index] += delta * input_value;
            }
        }
    }

    fn apply_gradients(&mut self, gradients: &Gradients, learning_rate: f64, batch_len: usize) {
        let scale = learning_rate / batch_len as f64;
        for (parameter, gradient) in self.weights_0.iter_mut().zip(&gradients.weights_0) {
            *parameter -= scale * gradient;
        }
        for (parameter, gradient) in self.biases_0.iter_mut().zip(&gradients.biases_0) {
            *parameter -= scale * gradient;
        }
        for (parameter, gradient) in self.weights_1.iter_mut().zip(&gradients.weights_1) {
            *parameter -= scale * gradient;
        }
        for (parameter, gradient) in self.biases_1.iter_mut().zip(&gradients.biases_1) {
            *parameter -= scale * gradient;
        }
    }

    fn parameter_count(&self) -> usize {
        self.weights_0.len() + self.biases_0.len() + self.weights_1.len() + self.biases_1.len()
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(44 + self.parameter_count() * 8);
        bytes.extend_from_slice(MODEL_MAGIC);
        bytes.extend_from_slice(&MODEL_VERSION.to_le_bytes());
        for dimension in [self.input_size, self.hidden_size, self.output_size] {
            bytes.extend_from_slice(&(dimension as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&(self.parameter_count() as u64).to_le_bytes());
        for value in self
            .weights_0
            .iter()
            .chain(&self.biases_0)
            .chain(&self.weights_1)
            .chain(&self.biases_1)
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        const HEADER_LEN: usize = 44;
        if bytes.len() < HEADER_LEN {
            return invalid_data("truncated model header");
        }
        if &bytes[..8] != MODEL_MAGIC {
            return invalid_data("invalid model magic");
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes"));
        if version != MODEL_VERSION {
            return invalid_data(format!(
                "unsupported model version {version}, expected {MODEL_VERSION}"
            ));
        }
        let read_u64 = |offset: usize| {
            u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("eight bytes")) as usize
        };
        let input_size = read_u64(12);
        let hidden_size = read_u64(20);
        let output_size = read_u64(28);
        let declared_count = read_u64(36);
        let expected_count = input_size
            .checked_mul(hidden_size)
            .and_then(|count| count.checked_add(hidden_size))
            .and_then(|count| {
                hidden_size
                    .checked_mul(output_size)
                    .and_then(|n| count.checked_add(n))
            })
            .and_then(|count| count.checked_add(output_size))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "model size overflow"))?;
        if declared_count != expected_count {
            return invalid_data(format!(
                "declared parameter count {declared_count}, expected {expected_count}"
            ));
        }
        let expected_len = declared_count
            .checked_mul(8)
            .and_then(|length| length.checked_add(HEADER_LEN))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "model size overflow"))?;
        if bytes.len() != expected_len {
            return invalid_data(format!(
                "model length is {}, expected {expected_len}; file is truncated or has trailing data",
                bytes.len()
            ));
        }
        let values = bytes[HEADER_LEN..]
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight bytes")))
            .collect::<Vec<_>>();
        if values.iter().any(|value| !value.is_finite()) {
            return invalid_data("model contains a non-finite parameter");
        }
        let weights_0_end = input_size * hidden_size;
        let biases_0_end = weights_0_end + hidden_size;
        let weights_1_end = biases_0_end + hidden_size * output_size;
        Ok(Self {
            input_size,
            hidden_size,
            output_size,
            weights_0: values[..weights_0_end].to_vec(),
            biases_0: values[weights_0_end..biases_0_end].to_vec(),
            weights_1: values[biases_0_end..weights_1_end].to_vec(),
            biases_1: values[weights_1_end..].to_vec(),
        })
    }

    fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut file = File::create(path)?;
        file.write_all(&self.to_bytes())?;
        file.flush()
    }

    fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        let network = Self::from_bytes(&bytes)?;
        if (network.input_size, network.hidden_size, network.output_size)
            != (INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        {
            return invalid_data(format!(
                "model architecture is {} -> {} -> {}, expected {INPUT_SIZE} -> {HIDDEN_SIZE} -> {OUTPUT_SIZE}",
                network.input_size, network.hidden_size, network.output_size
            ));
        }
        Ok(network)
    }
}

struct ForwardCache {
    hidden_preactivations: Vec<f64>,
    hidden_activations: Vec<f64>,
    output_logits: Vec<f64>,
    probabilities: Vec<f64>,
}

impl ForwardCache {
    fn new(hidden_size: usize, output_size: usize) -> Self {
        Self {
            hidden_preactivations: vec![0.0; hidden_size],
            hidden_activations: vec![0.0; hidden_size],
            output_logits: vec![0.0; output_size],
            probabilities: vec![0.0; output_size],
        }
    }
}

struct Gradients {
    weights_0: Vec<f64>,
    biases_0: Vec<f64>,
    weights_1: Vec<f64>,
    biases_1: Vec<f64>,
}

impl Gradients {
    fn new(network: &Network) -> Self {
        Self {
            weights_0: vec![0.0; network.weights_0.len()],
            biases_0: vec![0.0; network.biases_0.len()],
            weights_1: vec![0.0; network.weights_1.len()],
            biases_1: vec![0.0; network.biases_1.len()],
        }
    }

    fn zero(&mut self) {
        self.weights_0.fill(0.0);
        self.biases_0.fill(0.0);
        self.weights_1.fill(0.0);
        self.biases_1.fill(0.0);
    }
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn stable_softmax(logits: &[f64], probabilities: &mut [f64]) {
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for (probability, logit) in probabilities.iter_mut().zip(logits) {
        *probability = (*logit - maximum).exp();
        sum += *probability;
    }
    for probability in probabilities {
        *probability /= sum;
    }
}

fn cross_entropy(probabilities: &[f64], target: usize) -> f64 {
    -probabilities[target].max(f64::MIN_POSITIVE).ln()
}

fn predicted_class(probabilities: &[f64]) -> usize {
    probabilities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map_or(0, |(index, _)| index)
}

fn normalize_image(image: &[u8], input: &mut [f64]) {
    for (normalized, pixel) in input.iter_mut().zip(image) {
        *normalized = *pixel as f64 / 255.0 - 0.5;
    }
}

#[derive(Default, Clone, Copy)]
struct Metrics {
    mean_loss: f64,
    correct: usize,
    count: usize,
    all_finite: bool,
    max_sum_deviation: f64,
}

impl Metrics {
    fn accuracy(self) -> f64 {
        self.correct as f64 / self.count as f64
    }

    fn print(self, name: &str) {
        println!(
            "{name:>10} | loss {:.6} | acc {:>6.2}% | {}/{} | finite {} | max |sum-1| {:.3e}",
            self.mean_loss,
            100.0 * self.accuracy(),
            self.correct,
            self.count,
            self.all_finite,
            self.max_sum_deviation
        );
    }
}

fn evaluate(
    network: &Network,
    dataset: &Dataset,
    range: std::ops::Range<usize>,
) -> io::Result<Metrics> {
    let mut input = vec![0.0; network.input_size];
    let mut cache = ForwardCache::new(network.hidden_size, network.output_size);
    let mut loss = 0.0;
    let mut correct = 0;
    let mut all_finite = true;
    let mut max_sum_deviation = 0.0_f64;
    let count = range.len();
    for index in range {
        normalize_image(dataset.image(index)?, &mut input);
        let target = dataset.label(index)?;
        network.forward(&input, &mut cache);
        loss += cross_entropy(&cache.probabilities, target);
        correct += usize::from(predicted_class(&cache.probabilities) == target);
        all_finite &= cache.probabilities.iter().all(|value| value.is_finite());
        all_finite &= cache.probabilities.iter().all(|value| *value >= 0.0);
        let deviation = (cache.probabilities.iter().sum::<f64>() - 1.0).abs();
        max_sum_deviation = max_sum_deviation.max(deviation);
    }
    Ok(Metrics {
        mean_loss: loss / count as f64,
        correct,
        count,
        all_finite,
        max_sum_deviation,
    })
}

fn train(
    network: &mut Network,
    dataset: &Dataset,
    config: TrainingConfig,
) -> io::Result<Vec<(Metrics, Metrics)>> {
    if dataset.len() < TRAIN_COUNT + VALIDATION_COUNT {
        return invalid_data(format!(
            "training dataset contains {}, expected at least {}",
            dataset.len(),
            TRAIN_COUNT + VALIDATION_COUNT
        ));
    }
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut indices = (0..TRAIN_COUNT).collect::<Vec<_>>();
    let mut input = vec![0.0; network.input_size];
    let mut cache = ForwardCache::new(network.hidden_size, network.output_size);
    let mut gradients = Gradients::new(network);
    let mut history = Vec::with_capacity(config.epochs);

    for epoch in 0..config.epochs {
        indices.shuffle(&mut rng);
        let mut training_loss = 0.0;
        let mut training_correct = 0;
        for batch in indices.chunks(config.batch_size) {
            gradients.zero();
            for &index in batch {
                normalize_image(dataset.image(index)?, &mut input);
                let target = dataset.label(index)?;
                network.forward(&input, &mut cache);
                training_loss += cross_entropy(&cache.probabilities, target);
                training_correct += usize::from(predicted_class(&cache.probabilities) == target);
                network.backward(&input, target, &cache, &mut gradients);
            }
            network.apply_gradients(&gradients, config.learning_rate, batch.len());
        }
        let training_metrics = Metrics {
            mean_loss: training_loss / TRAIN_COUNT as f64,
            correct: training_correct,
            count: TRAIN_COUNT,
            all_finite: true,
            max_sum_deviation: 0.0,
        };
        let validation_metrics = evaluate(
            network,
            dataset,
            TRAIN_COUNT..TRAIN_COUNT + VALIDATION_COUNT,
        )?;
        println!(
            "epoch {:>2}/{} | train loss {:.4} | train acc {:>6.2}% | val loss {:.4} | val acc {:>6.2}%",
            epoch + 1,
            config.epochs,
            training_metrics.mean_loss,
            100.0 * training_metrics.accuracy(),
            validation_metrics.mean_loss,
            100.0 * validation_metrics.accuracy()
        );
        history.push((training_metrics, validation_metrics));
    }
    Ok(history)
}

fn load_datasets() -> io::Result<(Dataset, Dataset)> {
    let training = Dataset::load("mnist/image_entrainement", "mnist/etiquette_entrainement")?;
    let test = Dataset::load("mnist/image_test", "mnist/etiquette_test")?;
    if training.len() != TRAIN_COUNT + VALIDATION_COUNT {
        return invalid_data(format!(
            "training record count is {}, expected 60000",
            training.len()
        ));
    }
    if test.len() != TEST_COUNT {
        return invalid_data(format!(
            "test record count is {}, expected {TEST_COUNT}",
            test.len()
        ));
    }
    Ok((training, test))
}

fn train_command(resume: bool) -> io::Result<()> {
    let start = Instant::now();
    let (training_data, test_data) = load_datasets()?;
    let mut network = if resume {
        println!("resuming compatible model from {MODEL_PATH}");
        Network::load(MODEL_PATH)?
    } else {
        println!("training fresh model; legacy model files are never consulted");
        Network::xavier(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, SEED)
    };
    println!(
        "architecture {INPUT_SIZE} -> {HIDDEN_SIZE} -> {OUTPUT_SIZE} | sigmoid hidden | softmax cross-entropy | Xavier | epochs {} | batch {} | lr {} | seed {}",
        DEFAULT_CONFIG.epochs,
        DEFAULT_CONFIG.batch_size,
        DEFAULT_CONFIG.learning_rate,
        DEFAULT_CONFIG.seed
    );
    let initial_validation = evaluate(
        &network,
        &training_data,
        TRAIN_COUNT..TRAIN_COUNT + VALIDATION_COUNT,
    )?;
    initial_validation.print("initial val");
    train(&mut network, &training_data, DEFAULT_CONFIG)?;
    let final_training = evaluate(&network, &training_data, 0..TRAIN_COUNT)?;
    let final_validation = evaluate(
        &network,
        &training_data,
        TRAIN_COUNT..TRAIN_COUNT + VALIDATION_COUNT,
    )?;
    let final_test = evaluate(&network, &test_data, 0..TEST_COUNT)?;
    final_training.print("train");
    final_validation.print("validation");
    final_test.print("test");
    network.save(MODEL_PATH)?;
    println!("saved version {MODEL_VERSION} model to {MODEL_PATH}");
    println!("runtime {:.3}s", start.elapsed().as_secs_f64());
    Ok(())
}

fn test_command() -> io::Result<()> {
    let start = Instant::now();
    let (_, test_data) = load_datasets()?;
    let network = Network::load(MODEL_PATH)?;
    let metrics = evaluate(&network, &test_data, 0..TEST_COUNT)?;
    metrics.print("test");
    println!(
        "runtime {:.3}s; model was not modified",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn overfit_command() -> io::Result<()> {
    const MAX_EPOCHS: usize = 2_000;
    const LEARNING_RATE: f64 = 0.5;
    let start = Instant::now();
    let (dataset, _) = load_datasets()?;
    let mut indices = vec![usize::MAX; OUTPUT_SIZE];
    for (index, label) in dataset.labels.iter().copied().enumerate() {
        let class = label as usize;
        if indices[class] == usize::MAX {
            indices[class] = index;
        }
        if indices.iter().all(|value| *value != usize::MAX) {
            break;
        }
    }
    let mut network = Network::xavier(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, SEED);
    let mut gradients = Gradients::new(&network);
    let mut cache = ForwardCache::new(HIDDEN_SIZE, OUTPUT_SIZE);
    let mut input = vec![0.0; INPUT_SIZE];
    let mut reached_epoch = None;
    let mut final_loss = f64::INFINITY;

    for epoch in 1..=MAX_EPOCHS {
        gradients.zero();
        for &index in &indices {
            normalize_image(dataset.image(index)?, &mut input);
            let target = dataset.label(index)?;
            network.forward(&input, &mut cache);
            network.backward(&input, target, &cache, &mut gradients);
        }
        network.apply_gradients(&gradients, LEARNING_RATE, indices.len());

        let mut correct = 0;
        let mut loss = 0.0;
        for &index in &indices {
            normalize_image(dataset.image(index)?, &mut input);
            let target = dataset.label(index)?;
            network.forward(&input, &mut cache);
            loss += cross_entropy(&cache.probabilities, target);
            correct += usize::from(predicted_class(&cache.probabilities) == target);
        }
        final_loss = loss / indices.len() as f64;
        if correct == indices.len() && final_loss < 0.05 {
            reached_epoch = Some(epoch);
            break;
        }
    }
    let epoch = reached_epoch.ok_or_else(|| {
        io::Error::other(format!(
            "failed to overfit {} MNIST examples to 100% accuracy and loss < 0.05 in {MAX_EPOCHS} epochs",
            indices.len()
        ))
    })?;
    println!(
        "tiny MNIST overfit | {}/{} correct (100.00%) | loss {:.6} | epoch {epoch}/{MAX_EPOCHS} | lr {LEARNING_RATE} | runtime {:.3}s",
        indices.len(),
        indices.len(),
        final_loss,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn usage() -> &'static str {
    "usage: neuronnes-mnist <train|resume|test|overfit>\n\
     train  initialize a fresh seeded model, train it, evaluate it, and save it\n\
     resume load the compatible softmax-v1 model, continue training, and save it\n\
     test   load and evaluate the model without changing it\n\
     overfit run the ten-image MNIST correctness smoke test without saving"
}

fn main() -> io::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("train") => train_command(false),
        Some("resume") => train_command(true),
        Some("test") => test_command(),
        Some("overfit") => overfit_command(),
        _ => Err(io::Error::new(io::ErrorKind::InvalidInput, usage())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_idx() -> (Vec<u8>, Vec<u8>) {
        let mut images = Vec::with_capacity(16 + INPUT_SIZE);
        images.extend_from_slice(&2051_u32.to_be_bytes());
        images.extend_from_slice(&1_u32.to_be_bytes());
        images.extend_from_slice(&(IMAGE_SIDE as u32).to_be_bytes());
        images.extend_from_slice(&(IMAGE_SIDE as u32).to_be_bytes());
        images.extend(std::iter::repeat_n(127, INPUT_SIZE));
        let mut labels = Vec::with_capacity(9);
        labels.extend_from_slice(&2049_u32.to_be_bytes());
        labels.extend_from_slice(&1_u32.to_be_bytes());
        labels.push(7);
        (images, labels)
    }

    fn loss_for(network: &Network, input: &[f64], target: usize) -> f64 {
        let mut cache = ForwardCache::new(network.hidden_size, network.output_size);
        network.forward(input, &mut cache);
        cross_entropy(&cache.probabilities, target)
    }

    fn assert_gradient<G, P>(
        network: &Network,
        input: &[f64],
        target: usize,
        analytical: f64,
        get: G,
        perturb: P,
    ) where
        G: Fn(&Network) -> f64,
        P: Fn(&mut Network, f64),
    {
        const EPSILON: f64 = 1e-5;
        let mut plus = network.clone();
        perturb(&mut plus, EPSILON);
        let mut minus = network.clone();
        perturb(&mut minus, -EPSILON);
        let numerical =
            (loss_for(&plus, input, target) - loss_for(&minus, input, target)) / (2.0 * EPSILON);
        let relative_error =
            (analytical - numerical).abs() / (analytical.abs() + numerical.abs()).max(1e-12);
        println!(
            "gradient analytical={analytical:.12e} numerical={numerical:.12e} relative_error={relative_error:.12e}"
        );
        assert!(
            relative_error < 1e-5,
            "gradient mismatch: analytical={analytical:.12e}, numerical={numerical:.12e}, relative_error={relative_error:.12e}, parameter={:.12e}",
            get(network)
        );
    }

    #[test]
    fn idx_loader_rejects_malformed_headers() {
        let (mut images, labels) = valid_idx();
        images[0..4].copy_from_slice(&123_u32.to_be_bytes());
        let error = Dataset::from_idx_bytes(&images, &labels).unwrap_err();
        assert!(error.to_string().contains("invalid image magic"));
    }

    #[test]
    fn idx_loader_rejects_incorrect_lengths_and_labels() {
        let (mut images, labels) = valid_idx();
        images.pop();
        assert!(
            Dataset::from_idx_bytes(&images, &labels)
                .unwrap_err()
                .to_string()
                .contains("invalid image file length")
        );
        let (images, mut labels) = valid_idx();
        labels[8] = 10;
        assert!(
            Dataset::from_idx_bytes(&images, &labels)
                .unwrap_err()
                .to_string()
                .contains("outside 0..=9")
        );
    }

    #[test]
    fn dataset_access_checks_bounds() {
        let (images, labels) = valid_idx();
        let dataset = Dataset::from_idx_bytes(&images, &labels).unwrap();
        assert_eq!(dataset.image(0).unwrap().len(), INPUT_SIZE);
        assert_eq!(dataset.label(0).unwrap(), 7);
        assert_eq!(
            dataset.image(1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            dataset.label(1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn softmax_is_finite_nonnegative_and_normalized() {
        let mut probabilities = [0.0; 3];
        stable_softmax(&[1001.0, 1002.0, 1003.0], &mut probabilities);
        assert!(
            probabilities
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn analytical_gradients_match_central_differences_and_descent_sign() {
        let network = Network::xavier(2, 3, 2, SEED);
        let input = [0.25, -0.4];
        let target = 1;
        let mut cache = ForwardCache::new(3, 2);
        let mut gradients = Gradients::new(&network);
        network.forward(&input, &mut cache);
        network.backward(&input, target, &cache, &mut gradients);

        assert_gradient(
            &network,
            &input,
            target,
            gradients.weights_0[0],
            |n| n.weights_0[0],
            |n, delta| n.weights_0[0] += delta,
        );
        assert_gradient(
            &network,
            &input,
            target,
            gradients.weights_0[5],
            |n| n.weights_0[5],
            |n, delta| n.weights_0[5] += delta,
        );
        assert_gradient(
            &network,
            &input,
            target,
            gradients.biases_0[1],
            |n| n.biases_0[1],
            |n, delta| n.biases_0[1] += delta,
        );
        assert_gradient(
            &network,
            &input,
            target,
            gradients.weights_1[0],
            |n| n.weights_1[0],
            |n, delta| n.weights_1[0] += delta,
        );
        assert_gradient(
            &network,
            &input,
            target,
            gradients.weights_1[5],
            |n| n.weights_1[5],
            |n, delta| n.weights_1[5] += delta,
        );
        assert_gradient(
            &network,
            &input,
            target,
            gradients.biases_1[1],
            |n| n.biases_1[1],
            |n, delta| n.biases_1[1] += delta,
        );

        let before = loss_for(&network, &input, target);
        let mut updated = network;
        updated.apply_gradients(&gradients, 0.01, 1);
        let after = loss_for(&updated, &input, target);
        assert!(after < before, "negative-gradient update must lower loss");
    }

    #[test]
    fn model_format_round_trips_and_rejects_bad_lengths() {
        let network = Network::xavier(2, 3, 2, SEED);
        let bytes = network.to_bytes();
        let loaded = Network::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.weights_0, network.weights_0);
        assert_eq!(loaded.biases_1, network.biases_1);

        let mut truncated = bytes.clone();
        truncated.pop();
        assert!(Network::from_bytes(&truncated).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(Network::from_bytes(&trailing).is_err());
    }
}
