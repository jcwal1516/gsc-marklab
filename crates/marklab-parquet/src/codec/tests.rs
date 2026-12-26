//! The files in `fixtures` hold the output of [`sample`] and [`repetitive`], compressed by the
//! reference command-line tools: gzip -9, brotli -q 11, zstd -19 and lz4 -9, and for the files
//! named "fast" brotli -q 3 and zstd -1 --no-check.

use std::fmt::Write;

use super::*;
use crate::format::CompressionCodec as Codec;

const WORDS: &str =
    "the tumor cells within this region were stained with haematoxylin and measured \
    from each slide in the patient cohort";

const SAMPLES: [(Codec, &[u8]); 6] = [
    (Codec::GZIP, include_bytes!("fixtures/sample.gz")),
    (Codec::BROTLI, include_bytes!("fixtures/sample.br")),
    (Codec::BROTLI, include_bytes!("fixtures/sample-fast.br")),
    (Codec::ZSTD, include_bytes!("fixtures/sample.zst")),
    (Codec::ZSTD, include_bytes!("fixtures/sample-fast.zst")),
    (Codec::LZ4, include_bytes!("fixtures/sample.lz4")),
];

const REPETITIVE: [(Codec, &[u8]); 4] = [
    (Codec::GZIP, include_bytes!("fixtures/repetitive.gz")),
    (Codec::BROTLI, include_bytes!("fixtures/repetitive.br")),
    (Codec::ZSTD, include_bytes!("fixtures/repetitive.zst")),
    (Codec::LZ4, include_bytes!("fixtures/repetitive.lz4")),
];

/// Text with English words and decimal numbers, then bytes that do not compress.
fn sample() -> Vec<u8> {
    let words = WORDS.split_whitespace().collect::<Vec<_>>();
    let mut state = 1_u64;
    let mut next = || {
        state = state * 48_271 % 2_147_483_647;
        state as usize
    };
    let mut text = String::new();
    for line in 0..400 {
        write!(text, "cell-{line:05}").expect("text");
        for _ in 0..3 {
            write!(text, " {}", words[next() % words.len()]).expect("text");
        }
        let (whole, fraction) = (next() % 1_000, next() % 100);
        writeln!(text, ",{whole}.{fraction:02}").expect("text");
    }
    let mut bytes = text.into_bytes();
    bytes.extend((0..2_000).map(|_| (next() >> 16) as u8));
    bytes
}

/// Text long enough to need several blocks in every format.
fn repetitive() -> Vec<u8> {
    (0..30_000)
        .flat_map(|row| format!("slide-{},{}\n", row / 500, row % 7).into_bytes())
        .collect()
}

#[test]
fn reads_what_the_reference_tools_write() {
    let sample = sample();
    for (index, (codec, bytes)) in SAMPLES.into_iter().enumerate() {
        let output = decompress(codec, bytes, sample.len()).expect("sample");
        assert!(output == sample, "sample {index} differs");
    }
    let repetitive = repetitive();
    for (codec, bytes) in REPETITIVE {
        let output = decompress(codec, bytes, repetitive.len()).expect("repetitive text");
        assert!(output == repetitive, "codec {} differs", codec.0);
    }
}

#[test]
fn reads_consecutive_gzip_members_and_zstd_frames() {
    let sample = sample();
    for (codec, bytes) in [SAMPLES[0], SAMPLES[3]] {
        let output = decompress(codec, &bytes.repeat(2), 2 * sample.len()).expect("two parts");
        assert!(output == sample.repeat(2));
    }
}

#[test]
fn reads_every_lz4_framing() {
    let sample = sample();
    // The frame header takes seven bytes, and the only block follows its size.
    let frame = SAMPLES[5].1;
    let size = u32::from_le_bytes(frame[7..11].try_into().expect("block size"));
    let block = &frame[11..11 + size as usize];
    let mut hadoop = (sample.len() as u32).to_be_bytes().to_vec();
    hadoop.extend(size.to_be_bytes());
    hadoop.extend(block);
    for (codec, bytes) in [
        (Codec::LZ4_RAW, block),
        (Codec::LZ4, block),
        (Codec::LZ4, &hadoop[..]),
    ] {
        assert!(decompress(codec, bytes, sample.len()).expect("LZ4") == sample);
    }
    assert!(decompress(Codec::LZ4_RAW, &hadoop, sample.len()).is_err());
}

#[test]
fn reads_snappy_elements() {
    // Literal "abcd", a four-byte copy from distance four, a six-byte copy from distance two,
    // and a copy with a four-byte distance.
    let bytes = [
        18,
        3 << 2,
        b'a',
        b'b',
        b'c',
        b'd',
        1,
        4,
        5 << 2 | 2,
        2,
        0,
        3 << 2 | 3,
        14,
        0,
        0,
        0,
    ];
    let output = decompress(Codec::SNAPPY, &bytes, 18).expect("Snappy");
    assert_eq!(output, b"abcdabcdcdcdcdabcd");
    // A literal whose length does not fit the tag.
    let mut long = vec![100, 60 << 2, 99];
    long.extend([7; 100]);
    let output = decompress(Codec::SNAPPY, &long, 100).expect("Snappy");
    assert_eq!(output, [7; 100]);
    // Distance zero, a distance before the start, and a wrong declared length.
    for (index, value) in [(7, 0), (7, 5), (0, 17)] {
        let mut wrong = bytes;
        wrong[index] = value;
        assert!(decompress(Codec::SNAPPY, &wrong, 18).is_err());
    }
}

#[test]
fn rejects_damaged_input_without_panicking() {
    let size = sample().len();
    for (codec, bytes) in SAMPLES {
        assert!(decompress(codec, bytes, size - 1).is_err());
        assert!(decompress(codec, bytes, size + 1).is_err());
        assert!(decompress(codec, &[], size).is_err());
        for end in (0..bytes.len()).step_by(97) {
            assert!(decompress(codec, &bytes[..end], size).is_err());
        }
        for index in (0..bytes.len()).step_by(31) {
            let mut damaged = bytes.to_vec();
            damaged[index] ^= 1 << (index % 8);
            let result = decompress(codec, &damaged, size);
            assert!(result.map_or(true, |output| output.len() == size));
        }
    }
    assert!(decompress(Codec::LZO, &[0], 1).is_err());
}

#[test]
fn checksums_match_published_values() {
    assert_eq!(checksum::crc32(b"123456789"), 0xcbf4_3926);
    assert_eq!(checksum::xxh32(b""), 0x02cc_5d05);
    assert_eq!(checksum::xxh64(b""), 0xef46_db37_51d8_e999);
}
