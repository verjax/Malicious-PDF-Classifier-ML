## PDF Feature Descriptions for Malware Classification

The **Trap4Phishing dataset** from UNB uses 40 extracted features for PDF files to classify them as malicious or benign. These features capture both structural and content-level characteristics of PDF documents. Here's a detailed explanation of each feature:

### **File Structure and Size Features**

**file_size**: The total size of the PDF document in bytes. Malicious PDFs may exhibit unusual sizes compared to benign documents. This is often used as a basic discriminator in detection systems.

**page_count**: The total number of pages in the PDF document. Malicious PDFs frequently have fewer pages, often just one page, making this a useful detection feature.

**title_chars**: The number of characters in the document title metadata. This captures information about the document's title field in its metadata properties.

### **Security and Encryption Features**

**encrypted**: A binary indicator (0 or 1) specifying whether the PDF is encrypted with a password or DRM protection. Encryption is sometimes used legitimately but can also conceal malicious content from analysis tools.

**metadata_size**: The total size in bytes of the PDF metadata (document properties, author, subject, creation date, etc.). Unusual metadata sizes may indicate tampering or malicious modification.

### **PDF Object and Stream Features**

**object_count**: The total number of objects in the PDF file. Objects are the fundamental building blocks of PDF structure, including dictionaries, streams, arrays, and other data types. Higher object counts may indicate more complex or obfuscated documents.

**font_object_count**: The number of font objects embedded in the PDF. Fonts can be embedded directly within PDFs, and counting them helps identify the document's composition.

**stream_count**: The total number of stream objects in the PDF. Streams are sequences of bytes that can contain compressed data, images, or content. Malicious PDFs often use multiple streams to hide malicious code.

**endstream_count**: The count of "endstream" keywords in the PDF file. This should match the stream_count in normal PDFs; discrepancies can indicate file corruption or intentional malformation used as an obfuscation technique.

**average_stream_size**: The average size in bytes of all stream objects in the document. This provides insight into the typical complexity of encoded data within the PDF.

**entropy_of_streams**: The Shannon entropy (randomness) of the data within stream objects. Malicious PDFs often show unusual entropy patterns—higher entropy may indicate compression or encryption of hidden payloads, while unusually low entropy might indicate uncompressed obfuscated code.

### **Cross-Reference Table Features**

**xref_count**: The total number of cross-reference (xref) tables in the PDF. The xref table is a lookup directory that maps each numbered object to its byte offset location within the file. Multiple xref tables can indicate incremental updates or file manipulation.

**xref_entries**: The total number of entries in all cross-reference tables combined. This includes pointers to every object in the document.

**trailer_count**: The number of trailer dictionaries in the PDF. Each trailer contains critical metadata including the location of the root object. Multiple trailers suggest incremental updates or hybrid PDF structures.

**startxref_count**: The count of "startxref" keywords in the PDF file. The startxref keyword indicates the byte offset to the xref table and should normally appear once at the end of a standard PDF.

### **PDF Syntax and Structure Integrity**

**valid_pdf_headers**: A binary indicator showing whether the PDF has valid header signatures (typically "%PDF-1.x"). This validates that the file begins with the proper PDF version declaration.

### **Content Features**

**image_count**: The total number of image objects embedded in the PDF. Images are represented as XObjects in PDFs.

**text_length**: The total number of characters of extractable text in the PDF document.

**colors_count**: The count of distinct colors used in the PDF document. This represents the color palette and can indicate the document's visual complexity.

### **Embedded Content Features**

**embedded_file_count**: The number of files embedded within the PDF (e.g., executable files, documents, archives). Embedded executable files are a strong indicator of malicious activity.

**average_embedded_file_count**: The average count of embedded files, likely calculated per page or per object type.

**richmedia_count**: The count of rich media objects, typically Flash content or embedded multimedia files. Rich media can contain executable code and is often associated with malicious PDFs.

### **JavaScript and Executable Code Features**

**js_count** and **javascript_count**: These count the occurrences of JavaScript code within the PDF. JavaScript is frequently used in malicious PDFs to trigger exploits or execute arbitrary code.

**uri_count**: The count of Uniform Resource Identifiers (URIs) and URLs embedded in the PDF. These may be used for drive-by downloads or phishing attacks.

**uses_nonstandard_port**: A binary indicator for whether the PDF contains URIs that use non-standard ports (anything other than 80, 443, etc.), which may indicate suspicious network activity.

### **PDF Action Objects Features**

**action_count**: The total count of Action objects in the PDF. Actions define what happens when events occur (like opening the document or clicking a button).

**openaction_count**: The count of /OpenAction entries, which automatically execute when the PDF is opened. Automatic execution is highly suspicious and a strong malware indicator.

**launch_count**: The count of /Launch actions that execute external programs or documents. Launch actions are particularly dangerous as they can execute system commands.

**submitform_count**: The count of form submission actions. Legitimate forms use this to submit data, but malicious PDFs may abuse it.

**aa_count**: The count of /AA (Additional Action) entries applied to pages or annotations. These trigger actions on various events and can execute JavaScript automatically.

### **Form-Related Features**

**acroform_count**: The count of AcroForm objects in the PDF. AcroForms are interactive forms with fillable fields. These can contain JavaScript code that executes when the form loads or is submitted.

**xfa_count**: The count of XFA (XML Forms Architecture) objects. XFA is an Adobe proprietary format for complex dynamic forms. XFA forms can contain executable code and scripts.

### **Compression and Filter Features**

**total_filters**: The total count of all filter objects used for compression or encoding in the document. Common filters include FlateDecode (zlib compression), ASCIIHexDecode, and ASCII85Decode.

**nested_filter_objects**: The count of cascaded or nested filters. When multiple filters are applied sequentially to the same stream, it indicates intentional obfuscation. For example, data compressed first with FlateDecode and then with ASCIIHexDecode.

**objstm_count**: The count of object streams (/ObjStm) in the PDF. Object streams are containers that can hold other objects and are often used to obfuscate content by grouping objects together.

### **Obfuscation Techniques**

**name_obfuscations**: The count of obfuscated names using hexadecimal encoding. In PDFs, special characters and keywords can be encoded as hex escape sequences (e.g., /Fl#61#74#65De#63#6f#64e for /FlateDecode). High obfuscation counts indicate intentional evasion attempts.

### **Advanced Malware Indicators**

**jbig2decode_count**: The count of JBIG2Decode filter usage. JBIG2 is a monochrome image compression standard. While legitimate, it's less common and has been exploited in zero-day attacks, particularly for vulnerabilities in older Adobe Reader versions.

**has_multiple_behavioral_keywords_in_one_object**: A binary flag indicating whether a single object contains multiple behavioral keywords associated with malicious activity (e.g., both JavaScript and Launch actions in the same object). This suggests intentional malicious design rather than innocent functionality.

### **Content Recognition Features**

**user_ocr**: A binary indicator showing whether the PDF has OCR (Optical Character Recognition) applied, typically found in scanned documents that have been processed to extract text from images. This is more common in benign documents (scanned invoices, forms, etc.) than in malicious ones.

### **Classification Label**

**label**: The target variable indicating whether the PDF is benign (0) or malicious (1). This is what the machine learning model is trained to predict.

## Feature Importance Context

According to the Trap4Phishing dataset documentation, these 40 features were extracted from PDFs, and through two-stage feature ranking (combining SHAP analysis and feature importance), only **10 features** were selected as the most discriminative for classification. The remaining 30 features, while useful for detection, are considered less critical for distinguishing malicious from benign PDFs when computational efficiency is a priority.