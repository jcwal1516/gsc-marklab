/// Bytes that one load and one store can copy.
pub(crate) const CHUNK: usize = 16;

/// Copies the first `length` bytes, and possibly some that follow them. Text values and matches in
/// compressed data are mostly short, and a copy of fixed size is faster than one of exact size.
#[inline]
pub(crate) fn copy_start(source: &[u8], target: &mut [u8], length: usize) {
    if length <= CHUNK {
        if let (Some(source), Some(target)) = (source.first_chunk(), target.first_chunk_mut()) {
            let source: &[u8; CHUNK] = source;
            *target = *source;
            return;
        }
    }
    target[..length].copy_from_slice(&source[..length]);
}
