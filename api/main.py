from pathlib import Path

import numpy as np
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from src.data.ingestion import (
    inspect_hdf5,
    load_hdf5_cube,
    load_geotiff_cube,
    get_cube_summary,
)
from src.pipeline import preprocess_hyperspectral_cube
from src.features.dataset import export_feature_dataset

app = FastAPI(
    title="TerraSpectra API",
    description="Hyperspectral data ingestion and processing API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_FORMATS = {".h5", ".hdf5", ".tif", ".tiff"}
MAX_UPLOAD_SIZE = 100 * 1024 * 1024


@app.get("/")
def root():
    return {
        "message": "TerraSpectra API is running",
        "status": "healthy",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/process")
async def process_dataset(
    file: UploadFile = File(...),
    dataset_key: str = Form(default=""),
):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload TIFF or HDF5.",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            size = 0

            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 100 MB upload limit.",
                    )

                temp_file.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        if extension in {".h5", ".hdf5"}:
            datasets = inspect_hdf5(temp_path)

            if not datasets:
                raise HTTPException(
                    status_code=400,
                    detail="No datasets found in the HDF5 file.",
                )

            if not dataset_key:
                return {
                    "status": "dataset_selection_required",
                    "filename": file.filename,
                    "datasets": [
                        {
                            "name": item["name"],
                            "shape": list(item["shape"]),
                            "dtype": item["dtype"],
                        }
                        for item in datasets
                    ],
                }

            cube = load_hdf5_cube(temp_path, dataset_key)
            valid_mask = None
            metadata = None

        else:
            cube, metadata = load_geotiff_cube(temp_path)
            valid_mask = metadata["valid_mask"]

        original_summary = get_cube_summary(cube)

        results = preprocess_hyperspectral_cube(
            cube,
            valid_mask=valid_mask,
        )

        feature_summary = results["feature_summary"]

        response = {
            "status": "success",
            "filename": file.filename,
            "file_size_bytes": size,
            "dataset_key": dataset_key or None,
            "original_cube": original_summary,
            "reduced_shape": list(results["reduced_shape"]),
            "pca_components": int(
                results["pca_model"].n_components_
            ),
            "explained_variance": float(
                results["explained_variance"]
            ),
            "explained_variance_ratio": [
                float(value)
                for value in results["explained_variance_ratio"]
            ],
            "cumulative_variance_ratio": [
                float(value)
                for value in np.cumsum(results["explained_variance_ratio"])
            ],
            "feature_names": results["feature_names"],
            "feature_count": results["feature_count"],
            "valid_pixel_count": results["valid_pixel_count"],
            "feature_summary": feature_summary,
        }

        if metadata is not None:
            response["metadata"] = {
                "width": metadata["width"],
                "height": metadata["height"],
                "bands": metadata["bands"],
                "crs": metadata["crs"],
                "dtype": list(metadata["dtype"]),
                "nodata": metadata["nodata"],
            }

        return response

    except HTTPException:
        raise

    except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(error)}",
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        await file.close()


@app.post("/api/export/features")
async def export_features(
    file: UploadFile = File(...),
    dataset_key: str = Form(default=""),
):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload TIFF or HDF5.",
        )

    temp_path = None
    output_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            size = 0

            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 100 MB upload limit.",
                    )

                temp_file.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        if extension in {".h5", ".hdf5"}:
            datasets = inspect_hdf5(temp_path)

            if not datasets:
                raise HTTPException(
                    status_code=400,
                    detail="No datasets found in the HDF5 file.",
                )

            if not dataset_key:
                return {
                    "status": "dataset_selection_required",
                    "datasets": [
                        {
                            "name": item["name"],
                            "shape": list(item["shape"]),
                            "dtype": item["dtype"],
                        }
                        for item in datasets
                    ],
                }

            cube = load_hdf5_cube(temp_path, dataset_key)
            valid_mask = None

        else:
            cube, metadata = load_geotiff_cube(temp_path)
            valid_mask = metadata["valid_mask"]

        results = preprocess_hyperspectral_cube(
            cube,
            valid_mask=valid_mask,
        )

        feature_result = {
            "spectral_features": results["spectral_features"],
            "feature_names": results["feature_names"],
            "valid_mask": results["valid_mask"],
        }

        with tempfile.NamedTemporaryFile(
            suffix=".csv",
            delete=False,
        ) as output_file:
            output_path = Path(output_file.name)

        export_feature_dataset(feature_result, output_path)

        return FileResponse(
            path=output_path,
            media_type="text/csv",
            filename="terraspectra_features.csv",
            background=BackgroundTask(
                output_path.unlink,
                missing_ok=True,
            ),
        )

    except HTTPException:
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        raise

    except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Feature export failed: {str(error)}",
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        await file.close()


@app.post("/api/preview/band")
async def preview_band(
    file: UploadFile = File(...),
    band_index: int = Form(...),
    dataset_key: str = Form(default=""),
):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload TIFF or HDF5.",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            size = 0

            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 100 MB upload limit.",
                    )

                temp_file.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        if extension in {".h5", ".hdf5"}:
            if not dataset_key:
                raise HTTPException(
                    status_code=400,
                    detail="Select an HDF5 dataset first.",
                )

            cube = load_hdf5_cube(temp_path, dataset_key)
        else:
            cube, _ = load_geotiff_cube(temp_path)

        band_count = cube.shape[2]

        if band_index < 0 or band_index >= band_count:
            raise HTTPException(
                status_code=400,
                detail=f"Band index must be between 0 and {band_count - 1}.",
            )

        band = np.asarray(cube[:, :, band_index], dtype=np.float64)
        finite_mask = np.isfinite(band)
        finite_values = band[finite_mask]

        if finite_values.size:
            band_min = float(finite_values.min())
            band_max = float(finite_values.max())
            band_mean = float(finite_values.mean())
            band_std = float(finite_values.std())
        else:
            band_min = None
            band_max = None
            band_mean = None
            band_std = None

        height, width = band.shape
        row_step = max(1, int(np.ceil(height / 256)))
        column_step = max(1, int(np.ceil(width / 256)))

        preview = band[::row_step, ::column_step]
        preview_finite = np.isfinite(preview)

        normalized_preview = np.zeros(preview.shape, dtype=np.uint8)

        if finite_values.size and band_max > band_min:
            normalized_preview[preview_finite] = (
                (preview[preview_finite] - band_min)
                / (band_max - band_min)
                * 255
            ).astype(np.uint8)
        elif finite_values.size:
            normalized_preview[preview_finite] = 127

        return {
            "status": "success",
            "filename": file.filename,
            "band_index": band_index,
            "band_count": band_count,
            "original_shape": [height, width],
            "preview_shape": list(normalized_preview.shape),
            "preview_data": normalized_preview.tolist(),
            "statistics": {
                "min": band_min,
                "max": band_max,
                "mean": band_mean,
                "std": band_std,
                "valid_pixels": int(finite_values.size),
                "missing_pixels": int(band.size - finite_values.size),
            },
        }

    except HTTPException:
        raise

    except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Band preview failed: {str(error)}",
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        await file.close()


@app.post("/api/compare/bands")
async def compare_bands(
    file: UploadFile = File(...),
    band_a: int = Form(...),
    band_b: int = Form(...),
    dataset_key: str = Form(default=""),
):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload TIFF or HDF5.",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            size = 0

            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 100 MB upload limit.",
                    )

                temp_file.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        if extension in {".h5", ".hdf5"}:
            if not dataset_key:
                raise HTTPException(
                    status_code=400,
                    detail="Select an HDF5 dataset first.",
                )
            cube = load_hdf5_cube(temp_path, dataset_key)
        else:
            cube, _ = load_geotiff_cube(temp_path)

        band_count = cube.shape[2]

        for index in (band_a, band_b):
            if index < 0 or index >= band_count:
                raise HTTPException(
                    status_code=400,
                    detail=f"Band indices must be between 0 and {band_count - 1}.",
                )

        def build_preview(index):
            band = np.asarray(cube[:, :, index], dtype=np.float64)
            finite_mask = np.isfinite(band)
            finite_values = band[finite_mask]

            height, width = band.shape
            row_step = max(1, int(np.ceil(height / 256)))
            column_step = max(1, int(np.ceil(width / 256)))

            preview = band[::row_step, ::column_step]
            preview_finite = np.isfinite(preview)
            normalized = np.zeros(preview.shape, dtype=np.uint8)

            if finite_values.size and finite_values.max() > finite_values.min():
                normalized[preview_finite] = (
                    (preview[preview_finite] - finite_values.min())
                    / (finite_values.max() - finite_values.min())
                    * 255
                ).astype(np.uint8)
            elif finite_values.size:
                normalized[preview_finite] = 127

            return {
                "band_index": index,
                "preview_data": normalized.tolist(),
                "preview_shape": list(normalized.shape),
                "statistics": {
                    "min": float(finite_values.min()) if finite_values.size else None,
                    "max": float(finite_values.max()) if finite_values.size else None,
                    "mean": float(finite_values.mean()) if finite_values.size else None,
                    "std": float(finite_values.std()) if finite_values.size else None,
                    "valid_pixels": int(finite_values.size),
                    "missing_pixels": int(band.size - finite_values.size),
                },
            }

        first = build_preview(band_a)
        second = build_preview(band_b)

        difference = (
            np.asarray(cube[:, :, band_a], dtype=np.float64)
            - np.asarray(cube[:, :, band_b], dtype=np.float64)
        )
        finite_difference = difference[np.isfinite(difference)]

        return {
            "status": "success",
            "filename": file.filename,
            "band_count": band_count,
            "original_shape": list(cube.shape[:2]),
            "band_a": first,
            "band_b": second,
            "difference_statistics": {
                "mean_difference": (
                    float(finite_difference.mean())
                    if finite_difference.size else None
                ),
                "mean_absolute_difference": (
                    float(np.abs(finite_difference).mean())
                    if finite_difference.size else None
                ),
                "max_absolute_difference": (
                    float(np.abs(finite_difference).max())
                    if finite_difference.size else None
                ),
                "valid_pixels": int(finite_difference.size),
            },
        }

    except HTTPException:
        raise

    except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Band comparison failed: {str(error)}",
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        await file.close()


@app.post("/api/spectral-signature")
async def spectral_signature(
    file: UploadFile = File(...),
    row: int = Form(...),
    column: int = Form(...),
    dataset_key: str = Form(default=""),
):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload TIFF or HDF5.",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            size = 0

            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 100 MB upload limit.",
                    )

                temp_file.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        if extension in {".h5", ".hdf5"}:
            if not dataset_key:
                raise HTTPException(
                    status_code=400,
                    detail="Select an HDF5 dataset first.",
                )

            cube = load_hdf5_cube(temp_path, dataset_key)
        else:
            cube, _ = load_geotiff_cube(temp_path)

        height, width, band_count = cube.shape

        if row < 0 or row >= height:
            raise HTTPException(
                status_code=400,
                detail=f"Row must be between 0 and {height - 1}.",
            )

        if column < 0 or column >= width:
            raise HTTPException(
                status_code=400,
                detail=f"Column must be between 0 and {width - 1}.",
            )

        spectrum = np.asarray(
            cube[row, column, :],
            dtype=np.float64,
        )

        valid_mask = np.isfinite(spectrum)

        values = [
            float(value) if valid else None
            for value, valid in zip(spectrum, valid_mask)
        ]

        valid_values = spectrum[valid_mask]

        return {
            "status": "success",
            "filename": file.filename,
            "row": row,
            "column": column,
            "band_count": band_count,
            "spectrum": values,
            "valid_bands": int(valid_mask.sum()),
            "missing_bands": int(band_count - valid_mask.sum()),
            "statistics": {
                "min": float(valid_values.min()) if valid_values.size else None,
                "max": float(valid_values.max()) if valid_values.size else None,
                "mean": float(valid_values.mean()) if valid_values.size else None,
                "std": float(valid_values.std()) if valid_values.size else None,
            },
        }

    except HTTPException:
        raise

    except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Spectral signature extraction failed: {str(error)}",
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

        await file.close()
