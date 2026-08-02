import "./binary";

declare module "./binary" {
  function decodeVectors(buffer: ArrayBuffer): {
    dimension: number;
    vectors: Float32Array<ArrayBuffer>;
  };
}
