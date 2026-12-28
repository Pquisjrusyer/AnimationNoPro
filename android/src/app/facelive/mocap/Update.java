// SPDX-License-Identifier: GPL-3.0-or-later
package app.facelive.mocap;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileNotFoundException;

/** The downloaded new version. Android's installer gets it from here, nobody else may read it. */
public final class Update extends ContentProvider {
    static final Uri LINK = Uri.parse("content://app.facelive.mocap.update/face_live.apk");
    static final String TYPE = "application/vnd.android.package-archive";

    static File file(Context context) {
        return new File(context.getCacheDir(), "update.apk");
    }

    @Override
    public boolean onCreate() {
        return true;
    }

    @Override
    public String getType(Uri link) {
        return TYPE;
    }

    @Override
    public ParcelFileDescriptor openFile(Uri link, String mode) throws FileNotFoundException {
        return ParcelFileDescriptor.open(file(getContext()), ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override
    public Cursor query(Uri link, String[] columns, String where, String[] values, String order) {
        MatrixCursor answer = new MatrixCursor(new String[] {OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE});
        answer.addRow(new Object[] {"face_live.apk", file(getContext()).length()});
        return answer;
    }

    @Override
    public Uri insert(Uri link, ContentValues values) {
        return null;
    }

    @Override
    public int update(Uri link, ContentValues values, String where, String[] names) {
        return 0;
    }

    @Override
    public int delete(Uri link, String where, String[] names) {
        return 0;
    }
}
