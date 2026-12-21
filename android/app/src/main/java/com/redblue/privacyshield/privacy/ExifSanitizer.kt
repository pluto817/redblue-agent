package com.redblue.privacyshield.privacy

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import com.redblue.privacyshield.model.ExifFinding
import com.redblue.privacyshield.model.ExifReport
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream

/**
 * Inspects and strips sensitive EXIF metadata (GPS, timestamps, camera fingerprint) on-device.
 */
object ExifSanitizer {

    private val sensitiveTags: List<Triple<String, String, Boolean>> = listOf(
        Triple(ExifInterface.TAG_GPS_LATITUDE, "GPS 纬度", true),
        Triple(ExifInterface.TAG_GPS_LONGITUDE, "GPS 经度", true),
        Triple(ExifInterface.TAG_GPS_ALTITUDE, "GPS 海拔", true),
        Triple(ExifInterface.TAG_GPS_DATESTAMP, "GPS 日期", true),
        Triple(ExifInterface.TAG_DATETIME_ORIGINAL, "拍摄时间", true),
        Triple(ExifInterface.TAG_DATETIME, "修改时间", false),
        Triple(ExifInterface.TAG_MAKE, "设备厂商", false),
        Triple(ExifInterface.TAG_MODEL, "设备型号", true),
        Triple(ExifInterface.TAG_SOFTWARE, "处理软件", false),
        Triple(ExifInterface.TAG_USER_COMMENT, "用户备注", true),
        Triple(ExifInterface.TAG_IMAGE_DESCRIPTION, "图像描述", false),
        Triple(ExifInterface.TAG_ARTIST, "作者信息", true),
    )

    fun inspectBytes(rawBytes: ByteArray): ExifReport {
        if (rawBytes.isEmpty()) {
            return ExifReport(hasSensitiveExif = false, hasGps = false, gpsSummary = null, findings = emptyList())
        }
        return try {
            val exif = ExifInterface(ByteArrayInputStream(rawBytes))
            val findings = mutableListOf<ExifFinding>()
            for ((tag, label, highRisk) in sensitiveTags) {
                val value = exif.getAttribute(tag)?.trim()
                if (!value.isNullOrEmpty()) {
                    findings.add(ExifFinding(tag = tag, label = label, value = value, isHighRisk = highRisk))
                }
            }
            val latLong = exif.latLong
            val gpsSummary = if (latLong != null) {
                String.format("%.5f, %.5f", latLong[0], latLong[1])
            } else {
                null
            }
            ExifReport(
                hasSensitiveExif = findings.isNotEmpty() || latLong != null,
                hasGps = latLong != null,
                gpsSummary = gpsSummary,
                findings = findings,
                stripped = false,
            )
        } catch (_: Exception) {
            ExifReport(hasSensitiveExif = false, hasGps = false, gpsSummary = null, findings = emptyList())
        }
    }

    fun readBytesFromUri(context: Context, uri: Uri): ByteArray {
        context.contentResolver.openInputStream(uri)?.use { input ->
            return input.readBytes()
        }
        error("无法读取所选图片内容")
    }

    /**
     * Decodes a display-safe Bitmap (capped at maxDimension px) with EXIF orientation applied.
     */
    fun decodeNormalizedBitmap(rawBytes: ByteArray, maxDimension: Int = 1600): Bitmap {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, boundsOpts)
        val srcW = boundsOpts.outWidth.coerceAtLeast(1)
        val srcH = boundsOpts.outHeight.coerceAtLeast(1)
        var inSampleSize = 1
        while ((srcW / inSampleSize) > maxDimension || (srcH / inSampleSize) > maxDimension) {
            inSampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            this.inSampleSize = inSampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts)
            ?: error("图片解码失败，请确认文件格式有效")

        val orientation = try {
            ExifInterface(ByteArrayInputStream(rawBytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL,
            )
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return applyOrientation(decoded, orientation)
    }

    /**
     * Re-encodes a Bitmap into clean JPEG/PNG bytes with zero EXIF metadata.
     */
    fun stripExifToCleanJpegBytes(bitmap: Bitmap, quality: Int = 95): ByteArray {
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, quality.coerceIn(70, 100), out)
        return out.toByteArray()
    }

    /**
     * Writes a clean EXIF-free image to cache/exports for secure sharing.
     */
    fun exportCleanImage(context: Context, bitmap: Bitmap, fileName: String = "shield_sanitized.jpg"): File {
        val exportDir = File(context.cacheDir, "exports").apply { mkdirs() }
        val target = File(exportDir, fileName)
        val cleanBytes = stripExifToCleanJpegBytes(bitmap, quality = 94)
        FileOutputStream(target).use { it.write(cleanBytes) }
        return target
    }

    private fun applyOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            else -> return bitmap
        }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) {
            bitmap.recycle()
        }
        return rotated
    }
}
