/// <reference types="vite/client" />

declare module "piexifjs" {
  interface ExifTree {
    "0th"?: Record<number, unknown>;
    Exif?: Record<number, unknown>;
    GPS?: Record<number, unknown>;
    Interop?: Record<number, unknown>;
    "1st"?: Record<number, unknown>;
    thumbnail?: string | null;
  }

  const piexif: {
    load(data: string): ExifTree;
    dump(exif: ExifTree): string;
    insert(exifBytes: string, jpeg: string): string;
  };

  export default piexif;
}

