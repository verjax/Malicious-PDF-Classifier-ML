# Trap4Phish

## Data Cleaning
Analyzed all the columns present in the Dataset. The following fields have no data (i.e. all zeroes), and were therefore dropped from the dataframe:
   1. `embedded_file_count`
   2. `average_embedded_file_count`
   3. `xref_count`
   4. `xref_entries`
   5. `submitform_count`
   6. `jbig2decode_count`
   7. `trailer_count`
   8. `startxref_count`


The following fields are all binary
   1. `label`
   2. `used_ocr`
   3. `valid pdf headers`
   4. `encrypted`
   5. `uses_non_standard_port`

The rest of the fields are numeric with the exception of the `filepath` field. This field is a text field, but just contains the `filepath` of the file from which the features were extracted. Even though information like `filename` can be extracted from this field, it is not a very useful feature for the type of ML models which will be trained. Thus this column is also dropped.

### Dataset explanation
There are several related data columns in the dataset, which essentially represent different measures of the same entity. These are outlined below:

- `stream_count`
	- `endstream_count`
	- `average_stream_size`
	- `entropy_of_stream`

The `endstream_count` should have a 1:1 ratio with `stream_count`, if it does not then that means there are signs of tampering, which can make it highly likely that the file is malicious. Therefore the delta of `stream_count` and `endstream_count` is more relevant to us rather than their actual values. The `average_stream_count` and `entropy_of_stream` are statistical quantities which describe statistical features of stream. 

`objstm_count` is object stream, and might sound related to streams, but fundamentally represents a different quantity, which is the number of object streams. Object streams contains compressed indirect objects packed together, while a normal stream is binary data which carries content, images, files etc. 


- object structure family
	- `image_count`
	- `font_object_count`
	- `page_count`
	- `metadata_size`

These fields represent structure of the document, and are calculated using regex except `metadata_size`, which is calculated as follows
```python
features["metadata_size"] = len(str(meta))
```


`object_count` is the count of all structuring elements in the file. It is calculated by the following code - 
```python
features["object_count"] = doc.xref_length()
```
It is a encapsulating column whose subparts are represented partially by other columns in the dataset. Upon conducting some analysis, we can see that .....
>[!warning] Do the Analysis of the Composition of `object_count`
>How much is accounted for in the dataset
>What composition does the Action, Stream, and Structure make up for `object_count`?
>A high action/stream family composition would indicate malware
>


- Action & Trigger Family
	- `action_count`
	- `aa_count`
	- `openaction_count`
	- `launch_count`
	- `js_count`
	- `javascript_count` 
	- `uri_count` 
	- `aa_count`
	- `launch_count` 
	- `submitform_count`
	- `acroform_count`

The fields above are all action related fields, and are calculated using regex. Based on these action fields, the field `has_multiple_behavioral_keywords_in_one_object` is calculated, whenever two or more of the following  keywords are detected in a block 
```python
 behaviors = ['/JS', '/Launch', '/URI', '/OpenAction', '/SubmitForm', '/JavaScript', '/AA']
```


Filter Family
- `total_filters`
	- `nested_filter_objects`

Related objects, total filters counts every occurance of filters, while `nested_filter_object` counts number of nested filter objects, which hints at obfuscation attempt, highly malicious activity. Thus this can be used along with a feature like `file_size` to normalize the number of filter objects based on file size. 

### Smart Transforms to apply
1. `visible_content_ratio`
	1. R = `(text_length + (image_count x factor))/file_size`
2. `obfuscation_density`
	1. `D = name_obfuscations/file_size`


